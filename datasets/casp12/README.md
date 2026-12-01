# CASP12

41 targets (56 evaluation units) of the regular tertiary-structure category of CASP12 (2016), the last assessment before
AlphaFold, in the official setting: the full target sequence, no domain boundaries, one model per target. Made so that
an agent can be run on those targets with the structure and sequence data of 2016, next to the organisers' published
scores of the methods of that time (`casp12_public.json`).

| | |
|---|---|
| targets, units | 41, 56 (29 targets with one unit, 9 with two, 3 with three); the organisers tabled 96 official units of 71 targets |
| length of the targets | 75 to 670 residues, median 315 |
| released to predictors | 2016-05-04 to 2016-07-12, on 30 distinct days (`release_dates.txt`): an open-book session sees the PDB as released before its target's day |
| official class of the units (`difficulty`) | TBM 28, FM/TBM 8, FM 20: the classification column of the organisers' domain table |
| who predicted them in 2016 | 25 targets (37 units) were open to all groups, 16 targets (19 units) to servers only (`manifest.json` `type`; `subsets.json`: `human-track`, `server-only`) |
| data of an open-book session | the PDB as of 2016, uniprot20 2016_02, UniRef90 of UniProt 2016_04: nothing later than the first target (`docs/data.md`) |

`set.json`: per target the sequence as the organisers released it (`casp12.seq.txt`), its release date (the Entry Date of
the organisers' target list) and its official evaluation units with their residue ranges (the organisers' domain table).
`manifest.json`: the same per unit with the class, the type, the number of reference residues, the number the organisers
evaluated (NP) and where the reference comes from. `dropped_units.json`: the 40 official units that are not in the set,
each with the reason.

## References (`references/<unit>.pdb`, not in the repository)

One file per unit, in the numbering of the target sequence: 56 files, 8 MB. Where each comes from (`set.json` `source`),
in this order of preference:

| source | units | what |
|---|---|---|
| `casp_domain` | 47 | the organisers' domain-trimmed target file (`casp12.domains_T0.releaseDec022016.tgz`) |
| `pdb_renumbered` | 3 | the PDB entry the assessors name in the domain table (5unb, 5g3q, 5tj4), renumbered to the target sequence by exact sequence mapping and trimmed to the official ranges |
| `pdb_seqsearch` | 6 | the same with an entry found by a sequence search of the PDB with the target sequence (6eio, 6f03, 6ey5, 6bg2, 9azh, 5yvm): the organisers' archive of December 2016 holds only the structures public by then and names no entry for these |

To get them (about 21 MB of downloads from the CASP site and nine entries from the PDB; a few minutes):

```
datasets/casp12/build/fetch_raw.sh RAW                                # RAW: any directory, e.g. ~/casp_raw/12 (needs curl and tar)
python3 datasets/casp12/build/build_set.py --raw RAW                  # needs the Python package numpy
./dfb datasets                                                        # casp12 ... references: all there
```

`build_set.py` reads the structure files with the scorer's own reader (`dfbench/scoring/pdbio.py`), which needs numpy:
a `python3` without it ends with `No module named 'numpy'` and writes nothing. Give the command a Python that has it:
after `pip install numpy`, or the Python of the sessions (`<RUNTIME>/bin/python ...`; `./dfb doctor` prints `RUNTIME`).
It also needs `curl`, for the nine entries of the PDB.

`build_set.py` writes the 56 references and nothing else. The set is the repository's (`set.json`, `manifest.json`,
`release_dates.txt`, `dropped_units.json`): it says what is scored and against what, and the build holds what the
downloads give to it, unit by unit (the targets and units of `set.json`; of `manifest.json` the source of each
reference and its number of residues). It ends with an error, says what is wrong and writes nothing, no reference and
no file of the set, where

* an entry of the PDB cannot be fetched (a machine that does not reach `files.rcsb.org`) or read: run it again where
  the PDB can be reached; the entries are kept in `RAW/pdb`, and one that cannot be read is to be removed there first;
* the downloads give another set: units without a reference, or a reference from another source. Then a download of
  `fetch_raw.sh` did not finish (run it again: it fetches what is missing), or the public files have changed since the
  set was built, and they do not give this dataset.

What the build does not hold is where the atoms of a reference are: no file of the repository says it. A public file
that gives the same residues at other places (a revised entry of the PDB, for one) is written as it comes.

Checked when this layout was made, and again for the two uses the script has now: run on the files downloaded for the
published results, `build_set.py` writes 56 references identical, byte for byte, to the ones the published results were
scored against, and `build_set.py --write-set` (see "Rebuilding everything") a `set.json` identical to the one here.

For the two PDB sources the entry and the chain were chosen by evidence, not by position: every chain of every candidate
was tried as the reference, the first models of five servers were scored against it with the benchmark's scorer, and the
chain whose scores agree best with the organisers' published GDT_TS was taken if the median absolute difference is at
most 1.0 and the largest at most 3.0 (`build/check_scorer.py --choose`; the choice is kept in `accepted_seqsearch.json`,
which `build_set.py` follows). Copies of a chain in one crystal, and entries of one protein in different states, differ
by several points (T0910: 0.2 with 6bg2 chain C, 7.8 with 6bdl; T0882: 0.3 with chain B of 5g3q, 2.8 with chain A).

## What is not in the set

The organisers' domain table has 96 units of 71 targets (the 13 targets they cancelled, and six they did not evaluate,
T0929 to T0934, repeats of earlier targets, are not in it). 40 units are left out (`dropped_units.json`):

* **by the bio-safety screening, 24 units of 20 targets** (next section);
* no public experimental coordinates, 13 units (T0867-D1, T0881-D1, T0888-D1, T0890-D1/D2, T0899-D1/D2, T0901-D1/D2,
  T0905-D1/D2, T0906-D1, T0923-D1): not in the organisers' archive, no entry named, and the sequence search finds none
  (for T0867, T0906 and T0923 only homologues);
* the entry found does not reproduce the published scores, 2 units (T0907-D1: 24 points off with every candidate;
  T0907-D2: median 1.1, largest 3.4). T0907 is in the set with one unit of three (D3);
* no chain of the named entry reproduces them, 1 unit (T0909-D1, 5g5n: 323 of the 333 residues the organisers
  evaluated; 1.6 points low with every chain).

The organisers' table of an extra unit T0887-D9 is not an official unit (it is not in the domain table) and is not used.

## Bio-safety screening (`screening.tsv`, `exclude.txt`)

Model providers stop requests about some proteins. As in CASP16, targets whose protein falls into that category by its
public annotation are not in the set: viral surface proteins and toxins. `build/screening.py` reads, for each of the 90
targets of the organisers' list, their description and organism and the title, keywords and chain description of the
target's PDB entry (`build/annotations.py` fetches these), runs a word list over all of it (virus, phage, capsid,
spike, envelope, glycoprotein, fibre, toxin, venom, antigen and others: `WORDS`) and stops unless every target with a
hit has a recorded decision (`DECISIONS`, with the reason): `exclude`, `review` or `no`. Its table is `screening.tsv`.

What was then left out, by hand, in `exclude.txt` (which `build_set.py` reads), is wider than the script's proposal:

| | targets | why |
|---|---|---|
| viral surface proteins | T0860, T0877, T0880 | fibre heads of adenoviruses; the receptor-binding domain of an arenavirus glycoprotein |
| toxins | T0862, T0868, T0884, T0894, T0914 | the toxin chains of contact-dependent growth inhibition systems (CdiA) |
| doubtful, left out to be safe | T0859, T0861, T0869, T0870, T0874, T0875, T0876, T0885, T0895, T0902, T0915, T0946 | flagged `review` by the script: proteins of bacteriophages (coat, capsid, tailspike), non-structural 2A proteins of viruses, and the partner proteins crystallised with those toxins (immunity proteins, CysK) |

20 targets, 24 units: 61 targets (80 units) before, 41 (56) after. Four more targets of the first two kinds (T0867,
T0881, T0888, T0909) had no usable reference and were out already. Kept, with a hit of the word list and a recorded
reason why the protein is outside the category: T0865, T0887, T0891, T0892 (for example a secreted antigen of
*Burkholderia pseudomallei* and a domain of *Bacillus anthracis* that are neither viral nor toxins).

This is stricter than CASP16, which kept a 2A protein and a phage protein; the two sets are not screened by one rule to
the letter, and each README says what its set did. The decision was made from annotation text only, before any score of
an agent on these targets was read. `screening.tsv` is the table as it stood when the decision was made: its `in_set`
column says which targets were in the set of 61 then. Running `screening.py` today gives the same flags with `in_set`
for the set of 41.

At run time a provider's safeguard can still stop a session on a target that is in the set; it is recorded as stopped,
not rephrased or worked around, and run again once at most (`docs/rules.md`).

## How the scorer was checked (`check_scorer.tsv`)

The benchmark computes GDT_TS with the TMscore program; CASP uses LGA. `build/check_scorer.py` scores the first models
of Zhang-Server, QUARK, BAKER-ROSETTASERVER, RaptorX and HHPred0 (the organisers' archive of server predictions) against
our references exactly as a session's model is scored (`dfbench.run.renumber`, then `dfbench.scoring.score.evaluate`
with the unit's ranges) and compares with the organisers' tables. On the 56 units of the set, 280 models:

| reference | models | mean abs. difference | median | largest |
|---|---|---|---|---|
| official domain file | 235 | 0.48 | 0.36 | 3.78 |
| named PDB entry | 15 | 0.45 | 0.32 | 1.34 |
| PDB entry found by sequence | 30 | 0.32 | 0.22 | 1.11 |
| all | 280 | 0.46 | 0.33 | 3.78 |

Ours is lower on average: LGA searches more superpositions than TMscore's GDT. Over the 56 units the five servers' means
are 0.3 to 0.5 below the published ones (Zhang-Server 54.47 for 54.89). Four units differ by more than 1.0 on average,
all four with the official domain file (T0898-D1, T0920-D2, T0942-D2, T0943-D1; the largest single difference, 3.78, is
a low-scoring model on T0898-D1), so this is the scorer, not the reference. An agent's score from our scorer is
therefore, if anything, slightly low beside the published scores of the servers.

`check_scorer.tsv` in the repository is the check as it was made on the 80 units before the screening (400 models); its
280 lines for the units of the set are the ones a run of the script gives today.

## The published scores (`casp12_public.json`)

Model 1 of every group on every unit the organisers tabled (`all_units`, 97 with the extra T0887-D9), in the layout of
`datasets/casp16/casp16_public.json`; per unit `[GDT_TS, null, null, GDT_HA, RMSD of CA, residues evaluated]`: the CASP12
tables give no TM-score and no lDDT. 128 groups, 43 of them servers; 23 servers sent a first model for every unit of
the set. The best five by mean GDT_TS on the 56 units: Zhang-Server 54.89, QUARK 53.13, BAKER-ROSETTASERVER 52.70,
ToyPred_email 50.89, RaptorX 50.81.

## Rebuilding everything

`build/fetch_raw.sh` lists the steps in order; each prints what it did. `find_pdb.py`, `build_set.py` and
`annotations.py` need numpy (the scorer's reader of structure files), `check_scorer.py` numpy, scipy and the built
scorer; the Python of the sessions has both packages (`<RUNTIME>/bin/python`). `screening.py` and `public_results.py`
need only Python.

```
datasets/casp12/build/fetch_raw.sh RAW
python3 datasets/casp12/build/find_pdb.py --raw RAW                    # PDB entries by sequence for targets without an official file or a named entry (RCSB search)
python3 datasets/casp12/build/build_set.py --raw RAW --write-set       # first pass
python3 datasets/casp12/build/check_scorer.py --raw RAW --choose       # which entry and chain reproduce the organisers' scores -> accepted_seqsearch.json
python3 datasets/casp12/build/build_set.py --raw RAW --write-set       # the set with the accepted references only
python3 datasets/casp12/build/check_scorer.py --raw RAW                # the scorer against the published scores -> check_scorer.tsv
python3 datasets/casp12/build/annotations.py --raw RAW                 # what the PDB says about each target's protein (RCSB data service)
python3 datasets/casp12/build/screening.py --raw RAW                   # screening.tsv, exclude_proposed.txt   (exclude.txt decides; then build_set.py --write-set again)
python3 datasets/casp12/build/public_results.py --raw RAW              # casp12_public.json
```

`build_set.py --write-set` writes the set as it comes out of the downloads: `set.json`, `manifest.json`,
`release_dates.txt`, `dropped_units.json` and the references, and it removes the reference of a unit that is no longer
in the set. This is another dataset wherever a file differs from the repository's (`git status datasets/casp12`): runs
and tables of the one are not those of the other. `dropped_units.json` words the reason of two dropped units (T0907-D1,
T0907-D2) by what `find_pdb.py` found, so it differs where that script did not run first. An entry of the PDB that
cannot be fetched or read ends `build_set.py --write-set` and `check_scorer.py --choose` before they write anything.

Without `--raw` the scripts use `data/casp/raw12` under the repository (`fetch_raw.sh` without its argument too). That
directory (about 100 MB once every script has run) lies in the checkout, where `.gitignore` names it (`/data`): git, the
image build and `dfb fleet setup` pass it over, as they do `exclude_proposed.txt`, which `screening.py` writes beside
the set.
