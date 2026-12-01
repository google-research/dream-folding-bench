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
"""Evaluator "rosetta": the Rosetta all-atom energy of the model (score function ref2015), computed with PyRosetta.

    rosetta.py model.pdb

WHAT KIND OF EVALUATOR THIS IS. Unlike the geometry and physics evaluators, the Rosetta energy is partly a KNOWLEDGE-BASED
score: several of its terms (backbone torsion preferences, side-chain rotamer preferences, the reference energies, the
hydrogen-bond geometry) were derived from the known structures in the Protein Data Bank and tuned so that native
structures score low. It has not seen the structure of YOUR protein, but it carries what proteins in general look like.

Reported: the total energy and its terms, in Rosetta energy units per residue; the residues with the worst energy; and
the same after a short relaxation (side chains repacked, then energy minimisation), with how far the atoms moved.

How to read it: lower is better for THIS chain; well-built native-like models are typically around -2 to -3 units per
residue after relaxation, models with overlaps are strongly positive. It finds badly built regions and can tell a
plausible model from an implausible one; a wrong fold that is well packed can still score well.
"""
import os
import sys
import time

T0 = time.time()
BUDGET = float(os.environ.get("EVALUATE_SECONDS", "90"))
try:
    import pyrosetta
    from pyrosetta import rosetta
except ImportError:
    sys.exit("the rosetta evaluator needs PyRosetta, which is not here")

TERMS = ("fa_atr", "fa_rep", "fa_sol", "fa_elec", "hbond_sr_bb", "hbond_lr_bb", "hbond_bb_sc", "hbond_sc", "rama_prepro", "omega", "fa_dun", "p_aa_pp", "pro_close", "dslf_fa13", "ref")
MEANING = dict(fa_atr="attraction between atoms", fa_rep="repulsion between atoms (overlaps)", fa_sol="solvation", fa_elec="electrostatics",
               hbond_sr_bb="backbone hydrogen bonds, near in sequence (helices)", hbond_lr_bb="backbone hydrogen bonds, far in sequence (sheets)",
               hbond_bb_sc="hydrogen bonds backbone to side chain", hbond_sc="hydrogen bonds between side chains",
               rama_prepro="backbone torsions (knowledge-based)", omega="peptide planes", fa_dun="side-chain rotamers (knowledge-based)",
               p_aa_pp="residue type at its backbone torsions (knowledge-based)", pro_close="proline rings", dslf_fa13="disulfides", ref="reference energies (fitted)")


def main():
    pyrosetta.init("-mute all -ignore_unrecognized_res -ignore_zero_occupancy false -load_PDB_components false", silent=True)
    try:
        pose = pyrosetta.pose_from_pdb(sys.argv[1])
    except Exception as ex:
        print("Rosetta cannot read this model:", str(ex).split("\n")[0][:300])
        return
    n = pose.total_residue()
    if not n:
        print("Rosetta found no residues in this file")
        return
    sfxn = pyrosetta.create_score_function("ref2015")

    def report(p, label):
        total = sfxn(p)
        e = p.energies()
        print(f"{label}: total {total / n:.2f} Rosetta energy units per residue ({total:.0f} in all)")
        tot = e.total_energies()
        for t in TERMS:
            v = tot[getattr(rosetta.core.scoring, t)] * sfxn.get_weight(getattr(rosetta.core.scoring, t))
            if abs(v) > 0.005 * n:
                print(f"  {t:12s} {v / n:9.2f}   {MEANING[t]}")
        per = sorted(((e.residue_total_energy(i), i) for i in range(1, n + 1)), reverse=True)
        print("  residues with the worst energy: " + ", ".join(f"{p.residue(i).name3().strip()}{p.pdb_info().number(i) if p.pdb_info() else i} {v:.0f}" for v, i in per[:12]))
        print(f"  residues above +10 units: {sum(1 for v, i in per if v > 10)} of {n}", flush=True)
        return total

    print(f"{n} residues read by Rosetta (missing side-chain atoms and hydrogens are added by Rosetta where the model lacks them)")
    e0 = report(pose, "\n1. THE MODEL AS IT STANDS")
    if time.time() - T0 > BUDGET * 0.5:
        print("\n2. RELAXATION: not done (no time left for it on a chain of this size)")
        return
    relaxed = pose.clone()
    task = rosetta.core.pack.task.TaskFactory.create_packer_task(relaxed)
    task.restrict_to_repacking()
    rosetta.core.pack.pack_rotamers(relaxed, sfxn, task)                                   # side chains re-placed, backbone as it is
    if time.time() - T0 < BUDGET * 0.7:
        mm = rosetta.core.kinematics.MoveMap()
        mm.set_bb(True)
        mm.set_chi(True)
        mover = rosetta.protocols.minimization_packing.MinMover(mm, sfxn, "lbfgs_armijo_nonmonotone", 0.01, True)
        mover.max_iter(100 if n < 400 else 40)
        mover.apply(relaxed)
    e1 = report(relaxed, "\n2. AFTER A SHORT RELAXATION (side chains repacked, then energy minimisation)")
    rms = rosetta.core.scoring.CA_rmsd(pose, relaxed)
    print(f"  the CA atoms moved by {rms:.2f} A (root mean square) in the relaxation; the energy fell by {(e0 - e1) / n:.2f} units per residue")
    print("\nA model that scores about -2 units per residue or lower after the relaxation, and hardly moves, is built like a real protein.")
    print("This does not say whether the fold is the right one.")
    print(f"({time.time() - T0:.0f} seconds)")


if __name__ == "__main__":
    main()
