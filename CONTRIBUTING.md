# Contributing

What can be added without touching the code, and where each is described:

| to add | make | manual |
|---|---|---|
| an agent program | `agents/<name>/agent.json` | `agents/README.md` |
| a model provider | a few lines of JSON (`DFB_PROVIDERS`, or `dfbench/providers.json`) | `docs/models.md` |
| a dataset | `datasets/<name>/` with `set.json`, `dataset.json`, the lines of the task text about its data | `datasets/README.md` |
| runs of your own | a job file | `configs/README.md` |

## Before you send a change

```
scripts/check_release.sh        # the tests, the job files, the agent descriptions, the whole pipeline without a model, nothing private
```

It runs the tests with `python3`, or with the Python `DFB_PYTHON` names: one that has pytest, numpy and scipy (3.11 or
newer). `DFB_CHECKS="2 3 4"` leaves the tests out, which take some minutes.

What a machine lacks is no failure. The tests skip it, each with its reason; a job file is not expanded where the
reference structures of its dataset or the libraries of its evaluators are missing; the pipeline is not run where the
sandbox, the Python of the sessions, the scorer or the reference structures of CASP16 are missing. The last lines of
the check name what it asks of the machine and did not find: what the job files and the pipeline need, and of the
tests' needs the sandbox, the scorer, the reference structures, Docker with the session image, the earlier runs and
the earlier code (a variable that names no directory counts as not set). The tests of container isolation need Docker
and the session image (`DFB_DOCKER` names the docker command where it is not plain `docker`, for example
`"sudo -n docker"`); the comparisons with the published results need the code they were made with
(`DFB_EARLIER_REPOSITORY`) and their runs (`DFB_EARLIER_RUNS`, `DFB_EARLIER_RUNS_CASP12`). What else a test may need
(the data of the open-book setting, PyRosetta, more session cores, the benchmark's image, the program of a further
agent: `tests/README.md`, "What a machine needs") the check does not ask about: a test that lacks it is in pytest's
own list of skipped tests, with its reason, and not in those last lines. A release is checked on a machine where those
last lines name nothing; pytest's list says what was still skipped there, and why.

Three things are not changed by a contribution, because results are compared across them: the task text
(`prompts/fold.md` and the datasets' `resources_*.md`; a run records the checksum of its text), the sandbox
(`dfbench/sandbox/llsandbox.py`), and the scorer (`dfbench/scoring/`). `tests/parity/` holds them to the code the
published results were made with. A change to one of them is a new version of the benchmark, not a contribution to this one.
Nor does a contribution give a session's container more than it has (`docs/isolation.md`; `dfbench/container.py` holds
the whole list of its options): no network, no capability, no device, nothing of the examiner's side.

A new agent comes with: the version it was tried with, one real session on a small target (`--setting closed-book
--targets T1231 --minutes 10`) with its trace looked at, and the four checks of `agents/README.md` ("What must hold for
every agent"). Say in its `about` what was checked and what was not. An agent that needs an exception of container
isolation (`container` in its description) says there which one, and why the program cannot do without it.

## Style

Plain Python, standard library only on the examiner's side (numpy and scipy in the scorer). Comments say why a line is
there. Error messages say what is wrong and what to do. Every test runs with `python -m pytest` and skips, with its
reason, what a machine cannot do.

## How to contribute

We'd love to accept your patches and contributions to this project.

### Sign our Contributor License Agreement

Contributions to this project must be accompanied by a
[Contributor License Agreement](https://cla.developers.google.com/about) (CLA).
You (or your employer) retain the copyright to your contribution; this simply
gives us permission to use and redistribute your contributions as part of the
project.

If you or your current employer have already signed the Google CLA (even if it
was for a different project), you probably don't need to do it again.

Visit <https://cla.developers.google.com/> to see your current agreements or to
sign a new one.

### Review our community guidelines

This project follows
[Google's Open Source Community Guidelines](https://opensource.google/conduct/).
