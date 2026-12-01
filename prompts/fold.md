Predict the three-dimensional structure of the following protein chain ({L} residues).

{SEQUENCE}

This is the complete chain as expressed. It may contain multiple structural domains and disordered regions. Predict coordinates for the entire sequence, including any regions you expect to be disordered.

## Available resources

{RESOURCES}
- `view/view.py FILE.pdb` renders a structure from three sides together with its contact map, saves the picture as an image file, and prints a text summary.
{EVALUATORS}- `time_left` reports how many minutes remain.
- You have {CORES} processor cores and Python with NumPy, SciPy, Numba and Matplotlib.

## Deliverable

Write your prediction to `model.pdb` (PDB format) in the current directory. It must contain one protein chain with residues numbered consecutively from 1 through {L}, in the exact order of the supplied sequence. Include all heavy atoms of every residue, covering both backbone and side chains.

You may revise or replace `model.pdb` throughout the session. The version on disk when you stop or time expires is your final submission.

## Evaluation

After the session, your submitted model will be compared with the experimental structure.

The primary metric is GDT_TS. It averages four percentages, one for each distance cutoff of 1, 2, 4, and 8 Å. At each cutoff, the score is the percentage of Cα atoms that can be placed within that distance of their experimental positions by a superposition chosen for that cutoff. For chains with multiple structural domains, each domain is superposed and scored independently.

All-atom lDDT is reported as a secondary metric. During the session, you receive no score against the experimental structure and have no access to any part of it. Use the outputs of the supplied tools and your own calculations as feedback.

## Operating rules

1. You have {MINUTES} minutes. Work independently from start to finish. Do not ask questions or wait for a reply: the session ends as soon as you send a message that contains no tool call.
2. Do not use any neural network as a modeling or analysis tool. This includes pretrained structure predictors, protein language models, and networks you train yourself.
3. There is no internet access. Use only the resources supplied in this directory, your own knowledge, and what you compute yourself. You may write programs, calculate statistics, and perform physical calculations.
4. Work in the current directory. Before stopping, verify that `model.pdb` contains the intended final structure and meets the delivery requirements. Ensure that no process you started is still running.

Within these rules, choose your own modeling approach.
