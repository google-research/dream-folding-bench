# CASP16

53 targets (75 evaluation units) of the regular tertiary-structure category of CASP16 (2024), in the official setting:
the full target sequence, no domain boundaries, one model per target, every official evaluation unit scored separately.

| | |
|---|---|
| targets, units | 53, 75 (41 targets with one unit, 6 with two, 2 with three, 4 with four) |
| length of the targets | 120 to 1,770 residues, median 380 |
| released to predictors | 2024-05-01 to 2024-08-01, on 33 distinct days: an open-book session sees the PDB as released before its target's day |
| class of the units (`difficulty`) | easy 25, medium 42, hard 8: the classification column of the organisers' domain table |
| references | all 75 come from the organisers' own domain-trimmed target files (`source`: `casp_domain`): 72 are those files as they are, three are those files less one residue (see "References") |

`set.json`: per target the sequence as the organisers released it (`casp16.T1.seq.txt`), its release date (the date
column of the organisers' domain table) and its official evaluation units with their residue ranges. `subsets.json`:
`v0`, 20 targets spread over difficulty, for a first look. `casp16_public.json`: the organisers' published scores of
the CASP16 groups on the same units, shown beside the agents' (`dataset.json`, `baselines`). `groups.json`: the classes
by which results are broken down.

## References (`references/<unit>.pdb`, not in the repository)

The official domain-trimmed target files of CASP16, in the numbering of the target sequence, one per unit and each
with the residues of the unit's official ranges (three of the organisers' files have one residue more: below): 75
files, 14 MB. Two commands get them from the public CASP archive (about 40 MB of downloads, under a minute):

```
datasets/casp16/build/fetch_raw.sh RAW                           # RAW: any directory, e.g. ~/casp_raw/16 (needs curl and tar)
python3 datasets/casp16/build/build_refs.py --raw RAW            # needs the Python package numpy
./dfb datasets                                                   # casp16 ... references: all there
```

`build_refs.py` reads the structure files with the scorer's own reader (`dfbench/scoring/pdbio.py`), which needs numpy:
a `python3` without it ends with `No module named 'numpy'` and writes nothing. Give the command a Python that has it:
after `pip install numpy`, or the Python of the sessions (`<RUNTIME>/bin/python ...`; `./dfb doctor` prints `RUNTIME`).
It also asks the PDB (`curl`, files.rcsb.org) for entries of units that are not in this dataset; where it cannot reach
the PDB it prints `ERR` lines for those and writes the 75 references all the same.

On a machine with Docker and no numpy, the Python of the benchmark's image does it (after `docker/build.sh`; `RAW` as
an absolute path):

```
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:$PWD" -v RAW:RAW -w "$PWD" --entrypoint /opt/dfb/session-python/bin/python \
    dream-folding-bench:1.0.0 datasets/casp16/build/build_refs.py --raw RAW
```

`fetch_raw.sh` downloads from `https://predictioncenter.org/download_area` (the domain files
`CASP16/targets/casp16.targets_monomer_trimmed2domains.tgz`, the full targets, the sequences, the result table with
the number of residues the organisers evaluated) and the organisers' domain table (`casp16/domains_summary.cgi`:
residue ranges, class and release date of every unit). A file gets its name in `RAW` when its transfer is complete:
where a download did not finish, run it again: it fetches what is missing. `build_refs.py` writes one reference per
official unit into `RAW/built/ref/` with `manifest.json` (where each came from) and `dropped_units.json`, then copies
the references of the 75 units of `set.json` to `references/`. A reference is kept only if its residue types match the
target sequence (95 % or more) and it covers at least 80 % of the residues the organisers evaluated.

A reference holds the residues of its unit's ranges in the organisers' domain table: `build_refs.py` trims every file
to them, the organisers' domain files too. For 72 units that leaves the organisers' file as it is, atom for atom. Three
of their files have one residue outside the ranges the table gives the unit, and the organisers evaluated it; the
reference is their file less that residue:

| unit | ranges in the domain table | the residue the organisers' file has besides | residues the organisers evaluated (NP) | residues of the reference |
|---|---|---|---|---|
| T1228v1-D3 | 301-401, 468-535 | 300 (the last residue of T1228v1-D2 in the table) | 170 | 169 |
| T1228v2-D3 | 301-401, 468-535 | 300 (the last residue of T1228v2-D2 in the table) | 170 | 169 |
| T1267s2-D1 | 2-481 | 482 | 464 | 463 |

Checked when this layout was made: run on the files downloaded for the published results, the two commands write 75
references that are identical, byte for byte, to the ones the published results were scored against; and the domain
archive downloaded from the CASP site on that day was the same file (SHA-256
`30e6bf992baed08695ebebe481711adea867b483015d30e18d170a0eee66ceb9`).

The scripts in `build/` are the ones that were used, with the paths of this layout (and `fetch_raw.sh` with the way it
writes a download, above). They also build the CASP15 units (which is why `fetch_raw.sh` fetches CASP15 files): those
are not part of this dataset. `build_refs.py` does not write `set.json`; the set is the 60 CASP16 targets it finds a
reference for, less the seven named below.

## Bio-safety screening: what was left out

CASP16 has 60 regular targets (85 units) with a public reference. Seven of them (10 units) are not in the set, because
their protein falls into the category that model providers' safeguards stop: viral surface proteins and toxins. The
rule was fixed before any agent's score was read and uses public annotation text only. A unit was marked if, in the
organisers' description of the target, in the chain's own PDB entry (description of the chain, its source organism, the
entry's title and keywords), or in the entry of a close relative already in the PDB (30 % identity or more over half of
the unit),

* the protein is of viral origin (the organism or description says virus, viral, virion) and a surface function is named
  (glycoprotein, spike, envelope, fusion, hemagglutinin, neuraminidase, receptor-binding, attachment, surface, capsid), or
* it is called a toxin (not an antitoxin), or the entry's keyword class is TOXIN.

A target with one marked unit was left out whole (a session folds the whole target).

| target | units | what it is | what the rule matched |
|---|---|---|---|
| T1206 | 1 | capsid spike of porcine astrovirus 4 | viral surface: the organisers' description, and its own entry (spike protein) |
| T1218 | 3 | Cry26Aa of *Bacillus thuringiensis* | toxin: close relatives in the PDB are insecticidal delta-endotoxins (Cry8Ea1, Cry1Aa) |
| T1234 | 1 | a protein of Haloferax tailed virus 1 (a virus of archaea) | viral surface: its own entry is of viral origin and names the capsid |
| T1235 | 1 | gp30 of the same virus, in the same entry | viral surface: as T1234 |
| T1240 | 2 | Bd3442 (the organisers name no organism) | viral surface: one of its two units has a close relative that is a bacteriophage tailspike protein |
| T1249v1, T1249v2 | 1 each | arenaviral spike complex (glycoprotein G1 of Sabia virus), two versions of one target | viral surface: the organisers' description, their own entries, close relatives |

Kept, to show where the line was drawn: T1207, a non-structural 2A protein of a viral polyprotein (nothing names a
surface function), and T1280, a domain of a bacteriophage protein (gp155 of phage K; likewise). The rule reads words,
not biology: it left out two proteins of a virus of archaea and a protein that resembles a phage tailspike, which a
reader may find over-cautious. The set is what it is; results are comparable because it is the same for everyone.

The program that applied the rule read files of an earlier project and is not part of this repository; the table above
is its recorded outcome, and `set.json` is the set that resulted. `datasets/casp12/build/screening.py` applies the same
reading to CASP12 and is in the repository.

At run time a provider's safeguard can still stop a session on a target that is in the set. Such a session is recorded
as stopped, is not rephrased or worked around, and is run again once at most (`docs/rules.md`).

## How the scorer was checked

The benchmark computes GDT_TS with the TMscore program; CASP uses LGA. On models of CASP16 groups downloaded from the
CASP archive, ten per unit, the two agreed with a mean absolute difference of about 0.3 GDT_TS (measured when the set
was built; the script of that check is not in the repository). `datasets/casp12/README.md` has the same check for
CASP12 with its script (mean absolute difference 0.46, ours lower).
