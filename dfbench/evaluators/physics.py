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
"""Evaluator "physics": the energy of the model in a physical force field. No knowledge of any protein structure.

    physics.py model.pdb

The force field is Amber14 (ff14SB) with an implicit-solvent model (GBn2), computed with OpenMM: bonds, angles,
torsions, van der Waals and electrostatic interactions, and solvation. Its parameters come from quantum chemistry and
from small molecules, not from the structures of proteins.

Reported: (1) the energy of the model as it stands (hydrogens added and relaxed, your heavy atoms not moved), split into
its terms, and the residues under the greatest strain; (2) after a short relaxation of all atoms: the energy, and how
far the atoms had to move to get there. Energies are in kJ/mol per residue.

How to read it: a lower energy means a more relaxed, physically more comfortable model of THIS chain; compare versions
of your own model with it. It finds overlaps, strain and bad contacts. It does not say which fold is right: a wrong fold
that is well packed can have a lower energy than the right fold built roughly.
"""
import os
import sys
import time

import numpy as np

T0 = time.time()
try:
    import openmm
    import openmm.app as app
    import openmm.unit as unit
except ImportError:
    sys.exit("the physics evaluator needs OpenMM, which is not here")

BUDGET = float(os.environ.get("EVALUATE_SECONDS", "90"))            # the relaxation stops when this is used up
GROUPS = {"HarmonicBondForce": (0, "bonds"), "HarmonicAngleForce": (1, "angles"), "PeriodicTorsionForce": (2, "torsions"),
          "NonbondedForce": (3, "van der Waals and electrostatics"), "CustomGBForce": (4, "solvation")}


def with_oxt(path):
    """The file as lines, with the last oxygen of the chain (OXT) added if the model has none (the force field needs it)."""
    lines = [x for x in open(path, errors="replace").read().split("\n") if x.startswith(("ATOM", "TER", "END"))]
    atoms = [x for x in lines if x.startswith("ATOM")]
    if not atoms:
        sys.exit("no ATOM records in this file")
    last = atoms[-1][21:27]
    res = {x[12:16].strip(): np.array([float(x[30:38]), float(x[38:46]), float(x[46:54])]) for x in atoms if x[21:27] == last}
    if "OXT" in res or not all(k in res for k in ("CA", "C", "O")):
        return lines
    axis = res["C"] - res["CA"]
    axis /= np.linalg.norm(axis)
    v = res["O"] - res["C"]
    oxt = res["C"] + 2 * np.dot(v, axis) * axis - v                    # O turned by 180 degrees about the CA-C line
    k = max(i for i, x in enumerate(lines) if x.startswith("ATOM"))
    lines.insert(k + 1, "ATOM  %5d  OXT %s%s   %8.3f%8.3f%8.3f  1.00  0.00           O" % (len(atoms) + 1, atoms[-1][17:20], atoms[-1][20:27], *oxt))
    return lines


def main():
    import io
    text = "\n".join(with_oxt(sys.argv[1])) + "\nEND\n"
    pdb = app.PDBFile(io.StringIO(text))
    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    model = app.Modeller(pdb.topology, pdb.positions)
    try:
        model.addHydrogens(ff)
        n_res = model.topology.getNumResidues()
        big = model.topology.getNumAtoms() > 2500
        system = ff.createSystem(model.topology, nonbondedMethod=app.CutoffNonPeriodic if big else app.NoCutoff,
                                 **(dict(nonbondedCutoff=1.6 * unit.nanometer) if big else {}), constraints=None)
    except Exception as ex:
        print("The force field cannot be applied to this model:", str(ex).split("\n")[0][:300])
        print("It needs every heavy atom of every residue under its standard name (see the geometry report for the residues that lack atoms).")
        return
    for f in system.getForces():
        f.setForceGroup(GROUPS.get(type(f).__name__, (5, "other"))[0])
    heavy = [a.index for a in model.topology.atoms() if a.element is not None and a.element.symbol != "H"]
    res_of = {a.index: a.residue for a in model.topology.atoms()}
    masses = [system.getParticleMass(i) for i in range(system.getNumParticles())]
    os.environ.setdefault("OPENMM_CPU_THREADS", "2")
    platform = openmm.Platform.getPlatformByName("CPU")

    def context(fixed_heavy):
        for i in range(system.getNumParticles()):
            system.setParticleMass(i, 0.0 if (fixed_heavy and i in heavy_set) else masses[i])
        c = openmm.Context(system, openmm.VerletIntegrator(0.001), platform, {"Threads": os.environ["OPENMM_CPU_THREADS"]})
        return c

    def terms(c):
        out = {}
        for name, (g, label) in GROUPS.items():
            out[label] = c.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) / n_res
        out["total"] = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) / n_res
        return out

    heavy_set = set(heavy)
    print(f"{n_res} residues, {len(heavy)} heavy atoms, {system.getNumParticles()} atoms with hydrogens; force field Amber14 with GBn2 implicit solvent"
          + (", interactions beyond 16 A left out" if big else ""), flush=True)
    c = context(True)
    c.setPositions(model.positions)
    done = 0
    while done < 120 and time.time() - T0 < BUDGET * 0.35:                         # hydrogens only: the heavy atoms stay where the model has them
        openmm.LocalEnergyMinimizer.minimize(c, 10.0, 20)
        done += 20
    e0 = terms(c)
    st = c.getState(getPositions=True, getForces=True)
    pos0 = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    del c
    c = context(False)                                                             # forces on the heavy atoms as they stand
    c.setPositions(pos0 * 0.1)
    force = np.linalg.norm(c.getState(getForces=True).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer), axis=1)
    strain = {}
    for i in heavy:
        r = res_of[i]
        strain[r] = max(strain.get(r, 0.0), float(force[i]))
    print("\n1. THE MODEL AS IT STANDS (your heavy atoms not moved), kJ/mol per residue")
    for k, v in e0.items():
        print(f"  {k:34s} {v:12.1f}")
    worst = sorted(strain.items(), key=lambda kv: -kv[1])[:12]
    print("  residues under the greatest strain (largest force on one of their heavy atoms, kJ/mol/nm): "
          + ", ".join(f"{r.name}{r.id} {v:.0f}" for r, v in worst))
    print(f"  heavy atoms with a force above 5,000 kJ/mol/nm (an overlap or a badly stretched bond): {int((force[heavy] > 5000).sum())} of {len(heavy)}", flush=True)
    if time.time() - T0 > BUDGET * 0.6:
        print("\n2. RELAXATION: not done (no time left for it on a chain of this size)")
        return
    sys.stdout.flush()
    steps, done = (20, 0)
    while time.time() - T0 < BUDGET * 0.85 and done < 400:                         # all atoms free, in small portions, as long as time allows
        openmm.LocalEnergyMinimizer.minimize(c, 10.0, steps)
        done += steps
    e1 = terms(c)
    pos1 = c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    moved = np.linalg.norm(pos1[heavy] - pos0[heavy], axis=1)
    by_res = {}
    for i, d in zip(heavy, moved):
        by_res[res_of[i]] = max(by_res.get(res_of[i], 0.0), float(d))
    print(f"\n2. AFTER A SHORT RELAXATION OF ALL ATOMS ({done} steps of energy minimisation), kJ/mol per residue")
    for k, v in e1.items():
        print(f"  {k:34s} {v:12.1f}   (change {v - e0[k]:+.1f})")
    print(f"  the heavy atoms moved by {float(np.sqrt((moved ** 2).mean())):.2f} A (root mean square); {int((moved > 1.0).sum())} of {len(heavy)} by more than 1 A")
    print("  residues that moved most: " + ", ".join(f"{r.name}{r.id} {v:.1f} A" for r, v in sorted(by_res.items(), key=lambda kv: -kv[1])[:12]))
    print("\nA model whose atoms hardly move and whose energy hardly falls in the relaxation is physically well formed as it stands.")
    print("Large falls and movements mark the places to rebuild. None of this says whether the fold is the right one.")
    print(f"({time.time() - T0:.0f} seconds)")


if __name__ == "__main__":
    main()
