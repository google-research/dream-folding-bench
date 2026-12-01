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
"""See a PDB file: pictures and a text summary.

    python3 view/view.py model.pdb [--out model.png]

Writes one picture (the chain from three sides, and its contact map) and prints a summary: residues present, chain
breaks, atoms that overlap, helices and strands, which segments touch. Needs numpy and matplotlib only.

Picture: the chain is drawn through its CA atoms (smoothed, so that a helix is a rod), coloured from blue (first residue) to red (last); helices are drawn
thick, strands medium, the rest thin; every 10th residue is numbered; parts further from the viewer are paler.
Helices and strands are recognised from the shape of the CA trace alone (approximate; no hydrogen-bond analysis).
"""
import argparse
import sys

import numpy as np


def read_pdb(path):
    """-> (residue numbers [n], residue names [n], CA coordinates [n, 3], all heavy atoms [(residue number, atom name, xyz)])."""
    ca, atoms, chain = {}, [], None
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM", "HETATM")) or line[76:78].strip() == "H" or line[12:16].strip().startswith("H"):
                continue
            chain = line[21] if chain is None else chain
            if line[21] != chain:
                continue
            try:
                num, xyz = int(line[22:26]), np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                continue
            atoms.append((num, line[12:16].strip(), xyz))
            if line[12:16].strip() == "CA":
                ca.setdefault(num, (line[17:20], xyz))
    nums = sorted(ca)
    return np.array(nums), [ca[n][0] for n in nums], np.array([ca[n][1] for n in nums]).reshape(-1, 3), atoms


def secondary(nums, X):
    """'H' helix, 'E' strand, '-' other, per residue, from CA geometry."""
    n = len(X)
    pos = {int(r): k for k, r in enumerate(nums)}

    def d(k, step):
        j = pos.get(int(nums[k]) + step)
        return None if j is None else float(np.linalg.norm(X[k] - X[j]))

    raw = []
    for k in range(n):
        d2, d3, d4 = d(k, 2), d(k, 3), d(k, 4)
        if None in (d2, d3, d4):
            raw.append("-")
        elif abs(d2 - 5.5) < 0.6 and abs(d3 - 5.2) < 0.8 and abs(d4 - 6.2) < 0.9:
            raw.append("H")
        elif d2 > 6.0 and d4 > 11.0:
            raw.append("e")
        else:
            raw.append("-")
    D = np.linalg.norm(X[:, None] - X[None], axis=-1) if n else np.zeros((0, 0))
    ss = []
    for k in range(n):                                    # an extended residue is a strand only next to another extended one
        partner = any(raw[j] == "e" and abs(int(nums[j]) - int(nums[k])) > 3 and D[k, j] < 5.6 for j in range(n)) if raw[k] == "e" else False
        ss.append("E" if partner else ("H" if raw[k] == "H" else "-"))
    for k in range(n - 4):                                # the last residues of a helix have no i+4 partner
        if ss[k] == "H" and ss[k + 1] == "H":
            for j in (k + 2, k + 3):
                if ss[j] == "-" and raw[j] != "e":
                    ss[j] = "H" if ss[k + 1] == "H" and d(k + 1, 3) is not None and abs(d(k + 1, 3) - 5.2) < 0.9 and j <= k + 3 and ss[j - 1] == "H" else ss[j]
    return "".join(ss)


def segments(nums, ss, kind, min_len):
    out, k = [], 0
    while k < len(ss):
        j = k
        while j + 1 < len(ss) and ss[j + 1] == ss[k] and nums[j + 1] == nums[j] + 1:
            j += 1
        if ss[k] == kind and j - k + 1 >= min_len:
            out.append((int(nums[k]), int(nums[j])))
        k = j + 1
    return out


def summary(nums, names, X, atoms):
    lines = []
    n = len(nums)
    lines.append(f"{n} residues with a CA atom, numbered {int(nums[0])} to {int(nums[-1])}; {len(atoms)} heavy atoms"
                 + ("" if len(atoms) > 4.5 * n else " (backbone or CA only: no side chains)"))
    missing = sorted(set(range(int(nums[0]), int(nums[-1]) + 1)) - set(int(x) for x in nums))
    if missing:
        lines.append(f"residues missing inside the chain: {len(missing)} ({_ranges(missing)})")
    step = np.linalg.norm(X[1:] - X[:-1], axis=1)
    consecutive = nums[1:] == nums[:-1] + 1
    breaks = [(int(nums[k]), int(nums[k + 1]), step[k]) for k in range(n - 1) if consecutive[k] and abs(step[k] - 3.8) > 0.4]
    lines.append("chain breaks (consecutive CA atoms not 3.8 A apart): " + (", ".join(f"{a}-{b} {s:.1f} A" for a, b, s in breaks[:15])
                                                                           + (f" ... {len(breaks)} in all" if len(breaks) > 15 else "") if breaks else "none"))
    P = np.array([a[2] for a in atoms])
    R = np.array([a[0] for a in atoms])
    clash = []
    if len(P) and len(P) < 40000:
        order = np.argsort(P[:, 0])
        Ps, Rs = P[order], R[order]
        for i in range(len(Ps)):
            j = i + 1
            while j < len(Ps) and Ps[j, 0] - Ps[i, 0] < 2.2:
                if abs(Rs[i] - Rs[j]) > 1 and np.linalg.norm(Ps[i] - Ps[j]) < 2.2:
                    clash.append((int(min(Rs[i], Rs[j])), int(max(Rs[i], Rs[j]))))
                j += 1
    pairs = sorted(set(clash))
    lines.append(f"overlapping atoms (closer than 2.2 A, residues not adjacent): {len(clash)}"
                 + (" between residues " + ", ".join(f"{a}/{b}" for a, b in pairs[:12]) + (" ..." if len(pairs) > 12 else "") if pairs else ""))
    rg = float(np.sqrt(((X - X.mean(0)) ** 2).sum(1).mean()))
    lines.append(f"radius of gyration {rg:.1f} A (a compact globule of {n} residues has about {2.2 * n ** 0.38:.1f} A)")
    ss = secondary(nums, X)
    H, E = segments(nums, ss, "H", 5), segments(nums, ss, "E", 3)
    lines.append("helices (approximate): " + (", ".join(f"{a}-{b}" for a, b in H) or "none"))
    lines.append("strands (approximate): " + (", ".join(f"{a}-{b}" for a, b in E) or "none"))
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    pos = {int(r): k for k, r in enumerate(nums)}
    elems = [("H", a, b) for a, b in H] + [("E", a, b) for a, b in E]
    elems.sort(key=lambda e: e[1])
    touch = []
    for i in range(len(elems)):
        for j in range(i + 1, len(elems)):
            A = [pos[r] for r in range(elems[i][1], elems[i][2] + 1)]
            B = [pos[r] for r in range(elems[j][1], elems[j][2] + 1)]
            sub = D[np.ix_(A, B)]
            lim = 5.6 if elems[i][0] == elems[j][0] == "E" else 8.0
            if (sub < lim).sum() >= 3:
                a, b = np.unravel_index(sub.argmin(), sub.shape)
                touch.append(f"{elems[i][0]}{elems[i][1]}-{elems[i][2]} with {elems[j][0]}{elems[j][1]}-{elems[j][2]} (closest {int(nums[A[a]])}/{int(nums[B[b]])}, {sub.min():.1f} A)")
    lines.append("segments that touch: " + ("; ".join(touch) if touch else "none"))
    return "\n".join(lines), ss


def _ranges(xs):
    out, a = [], xs[0]
    for p, q in zip(xs, xs[1:] + [None]):
        if q != p + 1:
            out.append(f"{a}-{p}" if p > a else f"{a}")
            a = q
    return ", ".join(out)


def picture(nums, X, ss, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    Y = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Y, full_matrices=False)
    Y = Y @ Vt.T                                           # principal axes: the first view shows the longest two
    S = Y.copy()                                           # smoothed for drawing: a helix becomes a rod along its axis
    for k in range(len(Y)):
        lo, hi = (k - 1, k + 3) if ss[k] == "H" else (k - 1, k + 2)
        near = [j for j in range(max(0, lo), min(len(Y), hi)) if abs(int(nums[j]) - int(nums[k])) <= 2]
        S[k] = Y[near].mean(0)
    Y = S
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.8))
    colour = cm.turbo(np.linspace(0.05, 0.95, len(X)))
    width = {"H": 6.0, "E": 4.0, "-": 1.6}
    for ax, (a, b, c), name in zip(axes[:3], ((0, 1, 2), (0, 2, 1), (1, 2, 0)), ("front", "top", "side")):
        depth = Y[:, c]
        lo, hi = depth.min(), depth.max() + 1e-6
        for k in np.argsort((depth[:-1] + depth[1:]) / 2):  # far segments first
            if nums[k + 1] != nums[k] + 1:
                continue
            alpha = 0.35 + 0.65 * ((depth[k] + depth[k + 1]) / 2 - lo) / (hi - lo)
            ax.plot(Y[k:k + 2, a], Y[k:k + 2, b], color=colour[k], lw=width[ss[k]], alpha=float(alpha), solid_capstyle="round")
        for k in range(len(X)):
            if nums[k] % 10 == 0 or k in (0, len(X) - 1):
                ax.annotate(str(int(nums[k])), (Y[k, a], Y[k, b]), fontsize=8, color="black", ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
        ax.set_aspect("equal")
        ax.set_title(f"{name} view (A)")
        ax.grid(alpha=0.2)
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    ax = axes[3]
    ax.imshow(D < 8.0, cmap="Greys", origin="lower", extent=(nums[0], nums[-1], nums[0], nums[-1]), interpolation="nearest")
    for k in range(len(X)):
        if ss[k] != "-":
            ax.plot([nums[k], nums[k] + 1], [nums[0]] * 2, color="red" if ss[k] == "H" else "blue", lw=6, solid_capstyle="butt")
    ax.set_title("contact map: CA atoms within 8 A (red bar helix, blue bar strand)")
    ax.set_xlabel("residue")
    ax.set_ylabel("residue")
    fig.suptitle(f"{title}: blue = first residue, red = last; thick helix, medium strand, thin other", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdb")
    ap.add_argument("--out", help="picture file (default: the PDB file's name with .png)")
    a = ap.parse_args()
    nums, names, X, atoms = read_pdb(a.pdb)
    if len(nums) < 5:
        sys.exit(f"{a.pdb}: fewer than 5 residues with a CA atom could be read")
    text, ss = summary(nums, names, X, atoms)
    out = a.out or (a.pdb[:-4] if a.pdb.lower().endswith(".pdb") else a.pdb) + ".png"
    picture(nums, X, ss, out, a.pdb)
    print(text)
    print(f"picture: {out}")


if __name__ == "__main__":
    main()
