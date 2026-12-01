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
"""Score a model against an experimental structure (examiner side; a session never runs this).

    from scoring.score import evaluate
    evaluate(model.pdb, reference.pdb, ranges=[[1, 119]])  ->  {"GDT_TS", "TM_score", "GDT_HA", "lDDT", "lDDT_CA", ...}
    python -m scoring.score MODEL.pdb REFERENCE.pdb [--ranges 1-119,140-200]

Residues correspond by residue number: the model is numbered along the target sequence, the reference carries the same
numbers. The model is the first chain of its file, restricted to the residues of the evaluation unit (`ranges`) that the
reference has; the order of the residues in the file and the names the file gives them play no part. Nothing else of the
file is read: other chains, and residues with an insertion code (pdbio.read_pdb, model=True).

  TM-score, GDT_TS, GDT_HA   the official TMscore program (Zhang and Skolnick; third_party/third_party/tmscore/TMscore.cpp, built by
                             dfbench/scoring/build.sh), CA atoms, normalised by the number of residues of the reference.
                             GDT_TS = mean share of CA atoms within 1, 2, 4, 8 A; GDT_HA: 0.5, 1, 2, 4 A; both 0-100.
  lDDT, lDDT_CA              all-atom and CA-only lDDT (Mariani et al. 2013): radius 15 A on the reference, thresholds
                             0.5 / 1 / 2 / 4 A, pairs between residues only, symmetric side-chain names resolved, atoms
                             missing in the model count as not preserved; no stereochemistry penalty. 0-1.
CASP itself uses LGA for GDT_TS; on CASP15/16 models the values of this scorer agree with the published ones within
0.3 on average (datasets/casp16/README.md).

A model that is no structure scores zero on every measure and is marked `degenerate`: atoms whose coordinates are not
numbers are left out, and if the CA atoms that remain lie at fewer than four different places nothing can be superposed.
Agents have written both (coordinates "nan"; every residue at the origin), and the TMscore program does not return on
either. The places are counted twice: as the atoms have them, and as the program reads them from the file it is given
(read_by_tmscore), because a coordinate that does not fit the eight columns of the PDB form is printed wide and read as
another number.

The program also has a time limit (time_limit). If it fails on a model or does not return in time, its three measures are
zero, the lDDT (which needs no program) is computed as for any model, and the result says what happened under `error`:
"the TM-score program did not return within N s (it had the processor for M s of them)", "... ended by signal N" or
"... ended with exit code N". M tells who kept the program from returning: near N, the model gave it that much work (no
published model needs a seventieth of its limit but one); far below N, the machine was busy with other things. What is no
doing of the model is raised, not scored: the program killed from outside (signal 9: a machine short of memory), a process
or a file the examiner could not get (OSError). A model file that cannot be read at all (more atoms in one residue of its
chain than any protein has: pdbio.read_pdb) raises ValueError.
"""
import argparse
import math
import os
import re
import signal
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pdbio import read_pdb, write_pdb  # noqa: E402

TMSCORE_BIN = os.path.join(HERE, "bin", "TMscore")


def in_ranges(n, ranges):
    return any(a <= n <= b for a, b in ranges)


# ------------------------------------------------------------------ TM-score program

# The time limit of one call of the program, for a reference of n residues: time_limit(n). What the program needs grows with
# about the square of the residues. Measured on every final model of the published runs (7,041 calls, six at a time on four
# cores): at most 0.9 s on a reference of up to 800 residues, 1.3 to 3.8 s on the two largest (1,551 and 1,651 residues).
# One model is far from that: 156 s on the largest reference with a core to itself, 204 s beside the others. Its coordinates
# are too wide for the columns, so the program reads its atoms tens of thousands of angstroms apart. The limit was 600 s
# for every unit. It stays that for the largest one, four times what that model needs, and falls with the square of the
# size to a minute, which is seventy times what the slowest published model of such a size needs.
TMSCORE_SECONDS = 60
TMSCORE_SECONDS_PER_PAIR = 0.0002


def time_limit(n):
    """Seconds one call of the program may take for a reference of n residues: 62 for 100, 78 for 300, 605 for 1,651."""
    return TMSCORE_SECONDS + TMSCORE_SECONDS_PER_PAIR * n * n


def _processor_seconds(pid):
    """The processor time a running process has used so far, in seconds (Linux: /proc/PID/stat); None where that cannot be read."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def run_tmscore(model_pdb, ref_pdb, seconds=None):
    with subprocess.Popen([TMSCORE_BIN, model_pdb, ref_pdb], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
        try:
            out, err = p.communicate(timeout=seconds or time_limit(0))
        except subprocess.TimeoutExpired as ex:
            ex.worked = _processor_seconds(p.pid)                        # asked before the program is ended: then it is gone
            p.kill()
            p.communicate()
            raise
        except BaseException:
            p.kill()
            raise
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, p.args, out, err)
    res = {}
    m = re.search(r'TM-score\s+=\s+([\d.]+)', out)
    res['tm'] = float(m.group(1)) if m else 0.0
    m = re.search(r'GDT-TS-score=\s*([\d.]+)', out)
    res['gdt_ts'] = 100 * float(m.group(1)) if m else 0.0
    m = re.search(r'GDT-HA-score=\s*([\d.]+)', out)
    res['gdt_ha'] = 100 * float(m.group(1)) if m else 0.0
    m = re.search(r'RMSD of  the common residues=\s*([\d.]+)', out)
    res['rmsd_common'] = float(m.group(1)) if m else None
    m = re.search(r'Number of residues in common=\s*(\d+)', out)
    res['n_common'] = int(m.group(1)) if m else 0
    if 'There is no common residues' in out or res['n_common'] == 0:
        res.update(tm=0.0, gdt_ts=0.0, gdt_ha=0.0)
    return res


# ------------------------------------------------------------------ lDDT

# Symmetric atom-name swaps (as in OpenStructure lDDT)
SYMM = {
    'ARG': [('NH1', 'NH2')],
    'ASP': [('OD1', 'OD2')],
    'GLU': [('OE1', 'OE2')],
    'PHE': [('CD1', 'CD2'), ('CE1', 'CE2')],
    'TYR': [('CD1', 'CD2'), ('CE1', 'CE2')],
    'LEU': [('CD1', 'CD2')],
    'VAL': [('CG1', 'CG2')],
}
THRESH = np.array([0.5, 1.0, 2.0, 4.0])


def _atoms(residues, ca_only):
    """Return list of (resnum, atom_name, xyz) for heavy atoms."""
    out = []
    for r in residues:
        for name, elem, xyz, _ in r['atoms']:
            if elem.upper() in ('H', 'D') or name.startswith('H') and elem == '':
                continue
            if ca_only and name != 'CA':
                continue
            if name == 'OXT':
                continue
            out.append((r['resnum'], name, xyz))
    return out


def lddt(model_res, ref_res, ca_only=False, radius=15.0):
    """Global lDDT of model vs reference (residue numbering correspondence)."""
    ref_atoms = _atoms(ref_res, ca_only)
    if not ref_atoms:
        return 0.0
    ref_rn = np.array([a[0] for a in ref_atoms])
    ref_xyz = np.array([a[2] for a in ref_atoms])
    model_map = {(a[0], a[1]): a[2] for a in _atoms(model_res, ca_only)}
    ref_resname = {r['resnum']: r['resname'] for r in ref_res}

    tree = cKDTree(ref_xyz)
    pairs = tree.query_pairs(radius, output_type='ndarray')
    pairs = pairs[ref_rn[pairs[:, 0]] != ref_rn[pairs[:, 1]]]  # inter-residue only
    if len(pairs) == 0:
        return 0.0
    i, j = pairs[:, 0], pairs[:, 1]
    d_ref = np.linalg.norm(ref_xyz[i] - ref_xyz[j], axis=1)

    def model_coords(swap_res=frozenset()):
        xyz = np.full_like(ref_xyz, np.nan)
        for k, (rn, name, _) in enumerate(ref_atoms):
            nm = name
            if rn in swap_res:
                for a, b in SYMM.get(ref_resname[rn], []):
                    if name == a:
                        nm = b
                    elif name == b:
                        nm = a
            c = model_map.get((rn, nm))
            if c is not None:
                xyz[k] = c
        return xyz

    def per_pair_score(xyz):
        d_mod = np.linalg.norm(xyz[i] - xyz[j], axis=1)
        diff = np.abs(d_mod - d_ref)
        s = (diff[:, None] < THRESH[None, :]).sum(1).astype(float)  # NaN -> False
        return s

    xyz = model_coords()
    if not ca_only:
        # resolve symmetric naming per residue: swap if it increases that residue's local score
        P = len(pairs)
        both = np.concatenate([ref_rn[i], ref_rn[j]])
        pid = np.concatenate([np.arange(P), np.arange(P)])
        order = np.argsort(both, kind='stable')
        both_s, pid_s = both[order], pid[order]
        xyz_all_sw = model_coords(frozenset(r for r, nm in ref_resname.items() if nm in SYMM))
        swap = set()
        for rn, rname in ref_resname.items():
            if rname not in SYMM:
                continue
            lo, hi = np.searchsorted(both_s, [rn, rn + 1])
            sel = pid_s[lo:hi]
            if len(sel) == 0:
                continue
            xyz_sw = xyz.copy()
            atoms_rn = ref_rn == rn
            xyz_sw[atoms_rn] = xyz_all_sw[atoms_rn]
            ii, jj, dr = i[sel], j[sel], d_ref[sel]
            def sc(X):
                diff = np.abs(np.linalg.norm(X[ii] - X[jj], axis=1) - dr)
                return (diff[:, None] < THRESH[None, :]).sum()
            if sc(xyz_sw) > sc(xyz):
                swap.add(rn)
        if swap:
            xyz = model_coords(frozenset(swap))
    s = per_pair_score(xyz)
    return float(s.sum() / (4.0 * len(pairs)))


# ------------------------------------------------------------------ main API

def select_model_chain(residues, chain=None):
    """The residues of one chain: of the named one, else of the first chain of the file (the chain of its first residue)."""
    if chain is None:
        chain = residues[0]['chain'] if residues else ' '
    return [r for r in residues if r['chain'] == chain]


def finite(residues):
    """The residues without the atoms whose coordinates are not numbers; a residue left without atoms is dropped."""
    out = []
    for r in residues:
        atoms = [a for a in r['atoms'] if np.all(np.isfinite(a[2]))]
        if atoms:
            out.append(dict(r, atoms=atoms))
    return out


def _atof(text):
    """What C's atof() makes of these bytes: the decimal number they begin with, 0 if they begin with none."""
    m = re.match(rb'[ \t\n\v\f\r]*([+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)', text)
    return float(m.group(1)) if m else 0.0


def read_by_tmscore(path):
    """The places of the atoms the TM-score program takes from a file that write_pdb() wrote, as the program reads them
    (get_PDB_lines() and read_PDB() of third_party/tmscore/TMscore.cpp): of the first chain, up to a line TER or END, the lines ATOM of
    54 bytes or more whose atom name is " CA " (" C3'" in a residue whose name it takes for a nucleotide); each coordinate
    is the number that its eight bytes begin with. Where a coordinate is printed wider than eight columns (%8.3f of a number
    of 10,000 or more, or of -1,000 or less) these are not the numbers the atoms have: 1e30 is read as 10,000,000, and the
    two coordinates after it as further digits of the same number, the same for every such atom.  -> [(x, y, z)]"""
    places, chain = [], None
    with open(path, 'rb') as fh:
        for line in fh.read().split(b'\n'):
            if places and line[:3] in (b'END', b'TER'):
                break
            if len(line) < 54 or line[:6] != b'ATOM  ' or line[16:17] not in (b' ', b'A'):
                continue
            if line[12:16] != (b" C3'" if line[17:18] == b' ' and line[18:19] in (b' ', b'D') else b' CA '):
                continue
            if chain is not None and line[21:22] != chain:
                break
            chain = line[21:22]
            places.append(tuple(_atof(line[k:k + 8]) for k in (30, 38, 46)))
    return places


def no_structure(residues):
    """True if the CA atoms lie at fewer than four different places: nothing to superpose."""
    places = {tuple(np.round(xyz, 3)) for r in residues for name, _, xyz, _ in r['atoms'] if name == 'CA'}
    return len(places) < 4


def evaluate(model_path, ref_path, ranges=None, chain=None):
    """-> metrics of the model against the reference structure of one evaluation unit.
    ranges: [[first, last], ...] residue numbers of the unit (default: every residue of the reference)."""
    if not os.path.exists(TMSCORE_BIN):
        raise RuntimeError("dfbench/scoring/bin/TMscore is missing: run dfbench/scoring/build.sh")
    ref = read_pdb(ref_path)
    model = select_model_chain(read_pdb(model_path, model=chain is None), chain)
    ref_nums = {r['resnum'] for r in ref if not r['icode']}
    model_u = finite([r for r in model if not r['icode'] and (ranges is None or in_ranges(r['resnum'], ranges)) and r['resnum'] in ref_nums])
    model_u.sort(key=lambda r: r['resnum'])                              # (the program pairs the two files in one pass: a residue behind a higher number was lost)
    degenerate = bool(model_u) and no_structure(model_u)
    ref_type = {r['resnum']: r['resname'] for r in ref}
    mism = sum(1 for r in model_u if r['resname'] != ref_type[r['resnum']] and not (r['resname'] == 'MSE' and ref_type[r['resnum']] == 'MET'))
    with tempfile.TemporaryDirectory() as td:
        mp, rp = os.path.join(td, 'model.pdb'), os.path.join(td, 'ref.pdb')
        write_pdb(model_u, mp, chain='A', names=ref_type)
        write_pdb(ref, rp, chain='A')
        places = read_by_tmscore(mp)                                     # no structure for the program either: it does not return on one
        degenerate = degenerate or bool(model_u) and (len(set(places)) < 4 or not all(math.isfinite(v) for p in places for v in p))
        tm, failed = dict(tm=0.0, gdt_ts=0.0, gdt_ha=0.0, rmsd_common=None, n_common=0), None
        if model_u and not degenerate:
            try:
                tm = run_tmscore(mp, rp, time_limit(len(ref)))
            except subprocess.TimeoutExpired as ex:                      # the program's failure is no reason to lose the lDDT, which needs no program
                worked = getattr(ex, 'worked', None)
                failed = f"the TM-score program did not return within {ex.timeout:.0f} s" + ("" if worked is None else f" (it had the processor for {worked:.0f} s of them)")
            except subprocess.CalledProcessError as ex:
                if ex.returncode == -signal.SIGKILL:                     # ended from outside (a machine short of memory): no doing of the model, so no score of it
                    raise
                failed = "the TM-score program " + (f"ended by signal {-ex.returncode}" if ex.returncode < 0 else f"ended with exit code {ex.returncode}")
    out = dict(n_ref_residues=len(ref), n_model_residues_in_unit=len(model_u), n_resname_mismatch=mism,
               TM_score=round(tm['tm'], 4), GDT_TS=round(tm['gdt_ts'], 2), GDT_HA=round(tm['gdt_ha'], 2),
               lDDT=0.0 if degenerate else round(lddt(model_u, ref, ca_only=False), 4), lDDT_CA=0.0 if degenerate else round(lddt(model_u, ref, ca_only=True), 4),
               RMSD_common=tm['rmsd_common'])
    if degenerate:
        out['degenerate'] = True
    if failed:
        out['error'] = failed
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("reference")
    ap.add_argument("--ranges", default="")
    a = ap.parse_args()
    ranges = [[int(x) for x in r.split("-")] for r in a.ranges.split(",") if r] or None
    for k, v in evaluate(a.model, a.reference, ranges).items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()
