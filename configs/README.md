# Job files

A job file describes many runs; `./dfb run -c FILE` runs them on this machine, `./dfb fleet run -c FILE --nodes NODES`
on many (`docs/scaling.md`). `./dfb run -c FILE --dry-run` prints every run a file stands for and the command line of
each, and starts nothing. (A dry run is planned like a run: where the libraries of the runs' evaluators or the reference
structures of the dataset are missing it says so and prints no plan. `./dfb --docker run -c FILE --dry-run` has the
library of `physics` (`geometry` needs none). For `rosetta` the image holds only the place: PyRosetta, which has its own
licence, must be on this machine (`PYROSETTA_SITE`), and `--docker` mounts it (`docker/README.md`).
`datasets/README.md` says how the references are got.)

```toml
[defaults]                       # what every run of the file has unless its table says otherwise
dataset = "casp16"
minutes = 180
evaluator = "geometry,physics"   # one run with both; a LIST of such strings stands for one run per entry
attempts = 3                     # every run three times: ..._r1, ..._r2, ..._r3

[[runs]]
agent = "claude-code"
model = "vertex/claude-fable-5-2"
effort = "max"
setting = ["open-book", "closed-book"]     # a list: one run per value
fallback = ["claude-opus-5"]               # served when a session is run again after a safeguard's stop (docs/rules.md)
```

In a `[[runs]]` table any of `agent`, `model`, `setting`, `evaluator`, `minutes`, `effort` and `isolation` (`sandbox` or
`container`: `docs/isolation.md`) may be a list (all combinations are run). Other keys: `dataset`, `provider`, `targets`
(a list of target ids) or `subset`, `turns`, `n_concurrent` (sessions of the run at a time), `start_gap` (seconds
between two session starts), `shard`, `attempts`, `fallback`, `fallback_always`, `rerun`, `prune_mb` (after a session is
scored, the files of its workspace and of its private directory above this many megabytes are removed; the model
stays, and so does Gemini CLI's own record of a session's chat, whatever its size: it lies in that private directory,
and the tables read it to tell a session that ended on an empty answer), `env` (settings for the run's gateway, e.g.
`{GOOGLE_CLOUD_LOCATION = "eu"}`), `split` (read by `dfb fleet` only: the run may be divided over machines,
`docs/scaling.md`), `again` with `why` (sessions of a finished run that are run a second time by hand, `docs/rules.md`;
usually given on the command line. `./dfb run -c FILE` does it on the machine that holds the run; `dfb fleet` refuses a
file with the key), `name` (a template with `{agent}`, `{model}`, `{dataset}`, `{setting}`, `{evaluator}`, `{minutes}`,
`{effort}`, `{isolation}`, `{k}`). An unknown key is refused. But for `split`, each key is the option of that name of
`./dfb run`, with `_` for `-` (`./dfb run --help` says more; `turns` is `--max-turns`, `fallback` is
`--fallback-model`).

One file may hold runs of both isolations, but not for the benchmark in its image: `./dfb --docker run -c FILE` gives
the benchmark's container this machine's Docker socket when a run asks for container isolation, and the sessions of the
file's `sandbox` runs would run in that same container, beside the socket. Such a command stops and says so. Two files
and two commands, or the same command without `--docker`.

| file | what |
|---|---|
| `quick.toml` | one agent on the 20-target subset `v0` of CASP16, both settings, once: a first look. 40 sessions, against the 106 of one whole run of each setting, at about two fifths of their cost. Its board: `./dfb leaderboard -d casp16 --subset v0` |
| `paper_casp16.toml` | the main results: 12 models in 3 agent programs, open-book and closed-book, 3 runs each |
| `paper_casp16_ablation.toml` | the evaluator ablation: Rosetta instead of geometry + physics (4 models, 3 closed-book and 2 open-book runs each), and no evaluator (2 models, open-book, 3 runs each). With the Rosetta evaluator a session can also import PyRosetta itself (`docs/rules.md`) |
| `paper_casp12.toml` | CASP12 with the data of 2016: two models, 3 hours and 10 hours |

The `paper_*` files name the models through the providers the published runs used (Vertex AI; a ChatGPT login for
GPT). With API keys instead, change the provider before the `/` (`anthropic/...`, `google/...`, `openai/...`).
`n_concurrent` and `start_gap` in them are what the published runs used to stay within the endpoints' limits (where
the published runs of one model differed among themselves, the file's comment says how); they shape the load, not the
measurement.
