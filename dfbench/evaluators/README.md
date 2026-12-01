# Evaluators

By default a session has the evaluators `geometry` and `physics` (`--evaluator geometry,physics`, as in the published
main results). With `--evaluator none` it has none: the agent judges its model by what it can work out itself (looking
at it, comparing it with structures in `pdb/`, checking it against the alignment). With `--evaluator NAME[,NAME]` it has
the ones that are named. A session with evaluators gets a program it may call whenever it wants:

    evaluate/evaluate.py model.pdb            # every evaluator of this run
    evaluate/evaluate.py model.pdb --only geometry

and one more line in the task text that says so. Only the evaluators of the run are in the session's `evaluate/`.

Every report is kept: the program writes it to `evaluations/NNN.txt` in the session's directory (with the file it was
about, that file's checksum and the time), so the agent can look at earlier reports again; the trace keeps a copy the
session cannot change (`tNNN.trace/evaluations/`). The file is written part by part, as each evaluator finishes, and the
first line the program prints names it: agents call such a program as `timeout 140 ... | head -90`, and a call that is
cut short that way loses nothing that was finished (the last line of a whole report says `complete`). After the
session, the examiner's side runs the evaluators of the run on the versions of the model, asked for or not
(`tNNN.trace/evaluations_all/`; without `physics`, which takes minutes per model), so that a version has both what an
evaluator says and its true score. That is every version, unless a session kept more than 200 versions or the reports
take longer than 30 minutes: then as many as that, spread over the session, the last one among them. No session of the
published runs kept more than 175.

NONE OF THEM KNOWS THE TRUE STRUCTURE of the protein, or anything derived from it. They report whether a model is well
formed and plausible as a protein, never how close it is to the answer. The score against the experimental structure
is computed after the session, outside it (`tests/test_isolation.py`).

| name | what it reports | where its knowledge comes from | time |
|---|---|---|---|
| `geometry` | missing atoms, breaks in the chain, backbone bond lengths and angles, peptide planes (cis, twisted), handedness at CA, positive phi, overlapping atoms; radius of gyration, longest dimension, neighbours of apolar and polar residues (as measurements) | geometry only | under a second |
| `physics` | the energy in the Amber14 force field with GBn2 implicit solvent (OpenMM), term by term; residues under strain; after a short relaxation: the energy and how far the atoms moved | physics: quantum chemistry and small molecules | up to about 2 minutes (a relaxation of at most `EVALUATE_SECONDS` = 90 s) |
| `rosetta` | the Rosetta all-atom energy (ref2015, PyRosetta), term by term; the worst residues; the same after repacking and a short minimisation, with how far the CA atoms moved | partly KNOWLEDGE-BASED: several terms were derived from the known structures of the PDB and tuned on native structures | up to about 2 minutes (the same limit) |

A run with `rosetta` is a different test from one without: the session then has a score that carries what proteins in
general look like. Such runs are marked (`evaluators` in `run.json` and in every line of `units.jsonl`) and are not to be
quoted as "reasoning without a fitted model".

An evaluator runs inside the session, so the session can read its library and is told where it is
(`EVALUATE_PYTHONPATH_PHYSICS`, `EVALUATE_PYTHONPATH_ROSETTA`): programs of the agent's own can import it. With
`physics` that is OpenMM: force fields, energy minimisation, molecular dynamics. With `rosetta` it is PyRosetta, and
with it the whole Rosetta suite: a chain built from a sequence, side chains packed, a structure minimised and relaxed.
A run with `rosetta` therefore gives its sessions modelling software and not only this report. In the published runs
with this evaluator the agents' own programs built, changed or wrote structures with PyRosetta in 551 of the 1,060
sessions (`docs/rules.md`).

What each needs on the machine (`config.EVALUATORS`): `physics`: OpenMM (pip package `openmm`, a directory given by
`OPENMM_SITE`); `rosetta`: PyRosetta (its own licence: free for non-commercial use, not redistributable; `PYROSETTA_SITE`).
`python tests/test_evaluators.py MODEL.pdb` runs them inside a session's sandbox.

To add an evaluator: a program `dfbench/evaluators/NAME.py MODEL.pdb` that prints a report, an entry in `config.EVALUATORS`, and
its name in `ORDER` of `dfbench/evaluators/evaluate.py`.
