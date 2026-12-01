# The task text

ONE text for every agent, model, dataset and setting: `fold.md`. Runs differ in one block only, the lines that say which
data the session has. They are put where `fold.md` has `{RESOURCES}` and come from the dataset
(`datasets/<name>/resources_<setting>.md`) or, where a dataset has none for a setting, from here
(`resources_closed-book.md` is the same for every dataset). A run with evaluators gets one more line there
(`{EVALUATORS}`, written by `dfbench/tasktext.py` from the evaluators of the run); without evaluators the place is
empty. Everything else is the same to the letter.

The text states the task, what there is, what to deliver, how it is judged and the rules. It asks for no plan, notes or
announcements of steps: how an agent works is its own affair and part of what is measured.

`time_left` (a line of the text) is a program every session has: it prints the minutes that remain
(`dfbench/session_tools/time_left`).

Filled in per target: `{SEQUENCE}`, `{L}` (its length), `{CUTOFF}` (the release date of the target: the PDB the session
sees ends the day before), `{CORES}`, `{MINUTES}`.

The checksum of the text as a session got it (before the target is filled in) is stored with every run (`run.json`,
`prompt_md5`), and the leaderboard never puts runs with different task texts into one cell. (A row holds one cell per
setting, and the texts of two settings differ; runs whose text is not the one this code gives their kind of run stand
in a row of their own, which shows the checksum.) The checksums of the task texts this code gives. The first six are
the kinds of run that are published (`results/published`), and every published run recorded the checksum of its kind;
of the last two kinds no run is published:

| dataset | setting | evaluator | checksum | |
|---|---|---|---|---|
| casp16 | open-book | geometry,physics | `e634e596729c55310173aeefd5050018` | published |
| casp16 | closed-book | geometry,physics | `60f8b014ee5cbfe608eb3fc6353d1300` | published |
| casp16 | open-book | none | `2765c3e66fde8e94700dd0a026f33469` | published |
| casp16 | open-book | rosetta | `37a3312ad99920e01f1a25eef0490bf5` | published |
| casp16 | closed-book | rosetta | `1a19c2e636d017f3342375a09aaa5665` | published |
| casp12 | open-book | geometry,physics | `2b54b1864fffdd20eb8206f36613ed2f` | published |
| casp12 | closed-book | geometry,physics | `60f8b014ee5cbfe608eb3fc6353d1300` | (the closed-book text names no data: it is the same for both datasets) |
| casp12 | sequence-only | geometry,physics | `03044592e440b78084cf2ad4295282d5` | |

`tests/test_datasets.py` holds this table: the eight checksums against the code, and the six that are marked against the
records of the published runs. `./dfb run ... --dry-run` prints the checksum of the text a run would use.
