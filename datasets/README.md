# Datasets

A dataset is a directory here: the targets to fold, the experimental structures the models are scored against, and what
data a session of each setting is given. `./dfb run -d NAME`; `./dfb datasets` lists them, `./dfb datasets NAME` its targets.

| dataset | what | targets, evaluation units | references | data of the open-book setting |
|---|---|---|---|---|
| `casp16` | CASP16 (2024), official setting | 53, 75 | the organisers' domain files; `casp16/README.md` | PDB before each target's release (33 dates in 2024); UniRef30 2023_02, BFD, MGnify 2022_05 |
| `casp12` | CASP12 (2016), official setting, with the data of 2016 | 41, 56 | the organisers' domain files, and for 9 units the released PDB entry; `casp12/README.md` | PDB before each target's release (30 dates in 2016); uniprot20 2016_02, UniRef90 2016_04 |

Official setting: each target is folded once from its full sequence, without domain boundaries; the one model is scored
on every official evaluation unit (domain) of the target.

## What a dataset directory holds

```
set.json                  the targets: sequence, release date, evaluation units with their residue ranges and reference files
dataset.json              its sequence databases (name in a session, setting of the machine that says where each is), its
                          settings, how its units are classed, published scores to show beside the agents'
resources_<setting>.md    the lines of the task text that say which data a session of that setting has (prompts/README.md)
subsets.json              named lists of targets (--subset)
references/<unit>.pdb     one experimental structure per evaluation unit. NOT IN THE REPOSITORY: see below
build/                    the scripts that made set.json and make the references, as they were used (casp12: `build_set.py`
                          makes the references; with `--write-set` it is the use that made the set)
README.md                 where everything comes from, how to get the references, what was left out and why
```

`dfbench/datasets.py` describes `set.json` and `dataset.json` field by field.

## The reference structures are not in the repository

They are examiner-side files: no session can read them, and an image of the benchmark does not contain them. They are
public files of the CASP organisers and of the PDB; each dataset's `build/` gets and trims them, and its README gives the
commands. In short, with any directory for the downloads (needed: `curl`, `tar`, and a `python3` that has the package
numpy, which the scorer's reader of structure files uses; `pip install numpy`, or the Python of the sessions):

```
datasets/casp16/build/fetch_raw.sh ~/casp_raw/16 && python3 datasets/casp16/build/build_refs.py --raw ~/casp_raw/16      # 75 files, 14 MB; under a minute
datasets/casp12/build/fetch_raw.sh ~/casp_raw/12 && python3 datasets/casp12/build/build_set.py  --raw ~/casp_raw/12      # 56 files, 8 MB; a few minutes
./dfb datasets                                                                                                          # says "references: all there"
```

Both commands were run again on the published files when this layout was made: every reference they write is identical,
byte for byte, to the one the published results were scored against. A run refuses to start while a reference of its
dataset is missing. Neither command writes `set.json`. Where the downloads do not give a reference for every unit of
the set, the build says which are missing and ends with an error; the CASP12 build then writes nothing, and holds
each reference to the source the set names. `./dfb --docker ...` mounts `datasets/<name>/references` of the checkout
into the container.

## Bio-safety screening

Model providers stop requests about some proteins (their safeguards against biological misuse). Targets whose protein
falls into that category, by its public annotation, are not in the datasets: viral surface proteins and toxins, and, in
CASP12, every target that was doubtful by the same concern. This was decided once, from annotation text only, before
any score was looked at, and is the same for every agent and model; each dataset's README names the targets left out
and the reason recorded for each. A session that a provider's safeguard stops all the same is recorded as such, is
not rephrased or worked around, and is run again once at most (`docs/rules.md`).

## Adding a dataset

Make a directory with `set.json` and the references, in the form `dfbench/datasets.py` describes: per target the sequence
the agent is given, the release date (an open-book session sees the PDB as released before that date), the numbering of
the references, and one or more evaluation units, each with its residue ranges and its reference file. A dataset can be
used by path before it has a name here: `./dfb run -d path/to/dataset ...`.

* `dataset.json` names the sequence databases an open-book session gets (`seqdb`: the name it has in the session under
  `seqdb/`, and the setting of the machine file or environment that says where it is; without that setting it is looked
  for in `<DFB_DATA>/seqdb/<name>`) and the setting that names its dated PDB views (`pdb_views`, usually `PDB_VIEWS`).
* `resources_open-book.md` and `resources_sequence-only.md` hold the lines of the task text about that data; they must
  say what is really there. The closed-book lines are the same for every dataset (`prompts/resources_closed-book.md`).
* The data: sequence databases older than the targets, and the dated PDB views of the targets' release dates:
  `scripts/data/make_pdb_views.py --dataset path/to/dataset` (`docs/data.md`). `scripts/data/check_data.py -d NAME` checks them.
* Say in its README where the references come from, how the scorer was checked against published scores, and which
  targets were left out by the screening above.
