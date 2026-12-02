# Dream-Folding-Bench

**Can coding agents fold proteins on their own?**

Dream-Folding-Bench measures how well a general-purpose coding agent predicts the three-dimensional structure of a
protein from its amino-acid sequence when it may not call or train a neural network: no structure predictor, no protein
language model. One agent session gets one sequence, a terminal, a time budget and one CPU core. It leaves `model.pdb`.
The model is scored against the experimental structure.

[Project page](https://zhengkid.github.io/dream-folding-bench/) · Paper (coming soon)

```
./dfb run --agent claude-code --model vertex/claude-fable-5-2
```

One command: every target of CASP16, each in its own sandboxed session, scored. Any agent program, any model:

```
./dfb run -a codex       -m chatgpt/gpt-6.2-sol
./dfb run -a gemini-cli  -m google/gemini-4-neon --effort XHIGH --setting closed-book
./dfb run -a mini        -m openrouter/qwen/qwen3-coder -d casp12 -k 3
./dfb run -a path/to/your/agent.json -m yourprovider/your-model
```

## The benchmark at a glance

| | |
|---|---|
| **Task** | Given one amino-acid sequence, submit an all-atom structure of the full chain as `model.pdb`. The official CASP setting: the full target sequence, no domain boundaries, one model per target. |
| **Datasets** | `casp16`: 53 single-chain targets of CASP16 (2024), 75 official evaluation units. `casp12`: 41 targets of CASP12 (2016), 56 units, with the structure and sequence data of 2016: the last assessment before AlphaFold. |
| **Budget** | 3 hours and 1 CPU core per target (`--minutes`). No internet access. |
| **Rule** | No auxiliary neural network: no pretrained structure predictor, no protein language model, no network trained during the session. |
| **Closed-book** | No database and no search program: the agent has the sequence, what it knows, and what it can compute. |
| **Open-book** | The Protein Data Bank restricted to entries released before the target, sequence databases older than the targets, and the search tools HH-suite, MMseqs2 and HMMER. |
| **Tools** | **3D visual feedback:** a renderer draws any candidate structure from several viewpoints with its contact map, as an image the agent can look at. **Evaluator:** stereochemical checks and a force-field energy. Everything else the agent writes itself. |
| **Scoring** | After the session the submitted structure is compared with the experimental structure on the official evaluation units. GDT_TS is the primary metric; TM-score and lDDT are also reported (the lDDT compares distances only, without a check of stereochemistry, and is read beside GDT_TS: `docs/rules.md`). A missing or invalid submission scores zero. |

Each session runs in its own sandbox. Reference structures, scoring code and scores stay outside it. `docs/rules.md` has
the rules in full.

## Leaderboard

CASP16, 53 targets, 75 evaluation units; three hours and one core per target; mean GDT_TS over the units, mean and
standard deviation over three runs. The project page has TM-score, lDDT, every target, and replays of sessions.

| # | Model | Agent | Closed-book | Open-book |
|---|---|---|---|---|
| 1 | Claude Fable 5.2 | Claude Code | 24.1 ± 0.3 | **56.9 ± 0.2** |
| 2 | Gemini 4 Neon | Gemini CLI | 19.5 ± 0.9 | 55.3 ± 0.3 |
| 3 | GPT-6.2 Sol | Codex CLI | 17.7 ± 0.2 | 53.3 ± 1.3 |
| 4 | Claude Sonnet 5.5 | Claude Code | 18.4 ± 0.2 | 52.7 ± 1.7 |
| 5 | Claude Opus 5.5 | Claude Code | 20.3 ± 0.7 | 52.5 ± 0.9 |
| 6 | Claude Opus 5 | Claude Code | 18.4 ± 0.2 | 51.8 ± 0.3 |
| 7 | Claude Fable 5.1 ‡ | Claude Code | 18.0 ± 0.7 | 49.7 ± 1.8 |
| 8 | Gemini 4 Argon | Gemini CLI | 14.7 ± 1.3 | 46.9 ± 3.1 |
| 9 | Gemini 4 Carbon § | Gemini CLI | 15.4 ± 1.8 | 46.6 ± 1.1 |
| 10 | Gemini 3.8 Flash | Gemini CLI | 13.6 ± 0.3 | 40.0 ± 1.7 |
| 11 | Gemini 4 Hydrogen | Gemini CLI | 5.3 ± 1.1 | 36.0 ± 2.3 |
| 12 | Gemini 3.1 Pro | Gemini CLI | 9.1 ± 1.6 | 32.1 ± 4.5 |
| | *AlphaFold 3 (for reference: the CASP16 organisers' GDT_TS over the 73 of the 75 units it has a model for)* | | | *85.4* |

‡ The agent program's fallback model answered in 5% or more of the sessions (`docs/rules.md`).

§ Twelve sessions were run a second time by a decision that the rule for second attempts does not cover; without them
the scores are 14.8 and 42.5 (`docs/rules.md`).

On CASP12 with the data of 2016, Claude Fable 5.2 reaches 57.4 with ten hours a target and 55.9 with three; the best
automated server of that assessment, Zhang-Server, reached 54.9 on the same units.

`./dfb leaderboard results/published --evaluator geometry,physics` prints this table and the CASP12 runs, with TM-score
and, where the runs stored it, lDDT, from the per-unit scores of the published runs, which `results/` holds
(`--baselines` adds AlphaFold 3 and the other reference predictors). `./dfb leaderboard` prints the same for the runs
in your own runs directory.

## Quick start

Needed: Linux with a kernel of 6.12 or newer (the sandbox uses Landlock) on an x86-64 processor (with AVX2 for the
search tools of the open-book setting), Docker, and `python3`, 3.11 or newer. The two commands that get the reference
structures also need `curl`, `tar` and the Python package numpy (where the machine's Python has none, the image's does
it: `datasets/casp16/README.md`).

```
git clone https://github.com/google-research/dream-folding-bench && cd dream-folding-bench
docker/build.sh                                                     # the images: the sessions' environment, the agent programs, the scorer
datasets/casp16/build/fetch_raw.sh ~/casp_raw/16                    # the reference structures are not in the repository: two commands get
python3 datasets/casp16/build/build_refs.py --raw ~/casp_raw/16     # them from the public CASP archive (datasets/casp16/README.md)
./dfb --docker doctor --setting closed-book                         # is this machine ready for the closed-book setting, and what is missing
```

Where Docker needs `sudo`, say so first: `export DFB_DOCKER="sudo docker"`. `docker/build.sh` and every
`./dfb --docker ...` take the docker command from that variable.

Every run needs the reference structures of its dataset, also a run of one target. The doctor asks about one setting:
without `--setting` it asks about the open-book setting and names its data as missing until they are there (below).

Try the whole pipeline in a few seconds, without a model:

```
./dfb --docker run -a baseline-extended -m none --setting closed-book --targets T1231 --minutes 1
```

A first real run needs credentials for one provider and nothing else: the closed-book setting has no data.

```
export ANTHROPIC_API_KEY=...         # or OPENAI_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY; or `gcloud auth application-default login` for Vertex AI
./dfb --docker run -a claude-code -m anthropic/claude-fable-5-2 --setting closed-book --subset v0
./dfb leaderboard -d casp16 --subset v0      # the board over the subset: a plain `./dfb leaderboard` ranks only runs of the whole dataset
```

`--subset v0` is 20 targets spread over difficulty: 20 sessions of up to three hours, side by side where 20 cores are
free. In the published results a run of this kind cost about $620 with this model; `--targets T1231 --minutes 10` is one
session of ten minutes, to see first that everything works. The open-book setting needs the data (`docs/data.md`: a
mirror of the PDB with its dated views, about 100 GB, and the sequence databases, 2.3 TB for CASP16 or 57 GB for CASP12;
scripts that get and build each are in `scripts/data/`).

Without Docker: `./dfb doctor` says what a machine needs (`docker/README.md` shows how the image gets each piece).
The benchmark itself needs no installing: `./dfb` runs from the checkout. `pip install -e .` there adds the command
`dfb`; installed without its checkout (`pip install .`) the command cannot run, and says so: the agent descriptions,
the datasets and the task text are read from the checkout.

## Running

```
./dfb run -a AGENT -m [PROVIDER[:INTERFACE]/]MODEL
          [-d casp16|casp12]                     the dataset                                  (casp16)
          [--setting open-book|closed-book|sequence-only]                                     (open-book)
          [--evaluator geometry,physics|none|rosetta]                                         (geometry,physics)
          [--minutes 180] [--effort max]         the session's time; the model's effort       (180; the agent's own default)
          [--isolation sandbox|container]        how a session is isolated (below)            (sandbox)
          [-k 3]                                 repeat the run: mean and spread              (1)
          [-n 24]                                sessions at a time                           (one per free core)
          [--targets T1201,T1231 | --subset v0]  part of the dataset
          [--dry-run]                            print what would run, start nothing
./dfb run -c configs/paper_casp16.toml           many runs from a job file
./dfb run --help                                 every option: --provider, --max-turns, --fallback-model, --rerun, --shard, --prune-mb (disk), --env, --name, -o ...
```

Every session has one physical core to itself, so results do not depend on what else the machine does; a machine runs
as many sessions at a time as it has free cores, and several runs side by side share them. A run that is interrupted
goes on with the targets not yet scored when the same command is given again. Results are written to `runs/<name>/`.

The commands of this page are written without `--docker`. On a machine that has the image and nothing else, `run`,
`doctor`, `rescore` and `replay` are given as `./dfb --docker ...` (`DFB_DOCKER="sudo docker"` where Docker needs it);
`leaderboard`, `table`, `show` and `curve` need nothing but `python3`. A command given with `--docker` prints the place
of a run as `/runs/<name>`, its name inside the container: that is `runs/<name>/` here, and the replay pages of such a
command are in `runs/replays/<name>/`.

A session is isolated in one of two ways, chosen per run (`--isolation`) and stored with it. `sandbox`, the default: a
session is a process beside the benchmark's own, confined by the kernel (Landlock and seccomp) to its own directories,
the data of its setting and one local port. `container`: a session runs in a Docker container of its own, which has no
network, a read-only root and nothing of the benchmark's own side in it, and inside that container the same sandbox
confines the agent program by the same rules. It needs Docker and the session image, which `docker/build.sh` builds;
`./dfb doctor --isolation container` says whether a machine is ready for it, `./dfb setup` what it still lacks. The
published results were made the `sandbox` way. `docs/isolation.md` describes both, layer by layer, and what each does
not protect.

```
./dfb leaderboard                    # every run found, grouped by what was run, ranked; --by, --first-results, --baselines
./dfb table RUN1 RUN2                # runs side by side on the same units, with paired differences
./dfb show RUN                       # one run: every target, how each session ended
./dfb replay RUN                     # pages that replay the sessions in 3D
```

## Add your agent

An agent is one description file: how the program is started, how it is pointed at a model endpoint, what it prints.
No code of the benchmark names an agent.

```json
{
 "about": "My agent, run headless. One agent, no web tool, no memory across sessions.",
 "program": "myagent",
 "argv": ["{PROGRAM}", "--model", "{MODEL}", "--prompt", "{PROMPT}", "--json"],
 "endpoints": {"openai-chat": {"gateway_env": {"OPENAI_BASE_URL": "http://127.0.0.1:{PORT}/{SECRET}/v1",
                                               "OPENAI_API_KEY": "none-the-gateway-holds-the-credentials"}}},
 "stream": "generic-json"
}
```

```
./dfb run -a path/to/agent.json -m openrouter/some/model --setting closed-book --targets T1231 --minutes 10
```

With the image (`./dfb --docker run -a path/to/agent.json ...`) the description is mounted with its directory, and its
program must be in the container too: beside the description (`"program": "{AGENT_DIR}/myagent"`) or in a directory
named in `DFB_AGENT_PROGRAMS`. A description kept under `agents/` of this checkout is found by name in the image once
`DFB_AGENTS_PATH` names that directory (`agents/README.md`, step 2).

`agents/README.md` is the manual: every field, the kinds of endpoint, what a program must print (with an example of
each record), and the four things that must hold for an agent to be a fair entry (it cannot look anything up, nothing
carries over between sessions, one agent, whether the model sees pictures). Included: `claude-code`, `codex`,
`gemini-cli` (the published results), `mini`, the benchmark's own
minimal agent, which runs any model behind an OpenAI- or Anthropic-compatible endpoint, and `antigravity` (the
Antigravity CLI, under container isolation only: it runs every command in a pseudo-terminal and listens on local ports
of its own when a session starts, so its description asks for a container of its own with those two exceptions; four
sessions with a model were made with it, and no published result: `agents/antigravity/README.md`); these five work.
Two more descriptions are there that are not usable or not tested yet, and each says why: `opencode` (the program
aborts in the sandbox, where it may not read its own memory map, so its description asks for a container of its own
with that container's `/proc` readable; no session with a model has been made with it that way yet:
`agents/opencode/README.md`) and `grok` (written from its documentation, never run).

Beside the published description of Gemini CLI lies an optional one, `agents/gemini-cli-one-model.json`. Gemini CLI
makes model calls on its own account beside the agent's, most of them to small models of its own choice, which a
session's gateway refuses; with this description they go to the model under test, at the run's thinking level. The
program's check for loops then works, and it can end a session, so results made with it are results of another entry.
It was checked against a stand-in for the model and with one real session; the published results were made with the
other description (`agents/README.md`).

An agent program that runs its commands in a pseudo-terminal, that reads `/proc` when it starts, or that listens on a
local port of its own cannot run in the sandbox alone: on the machine itself those would be the terminals of the whole
account, the processes of the whole machine, and a port on the machine's own addresses. In a container of its own they
are that container's. Three things a session can therefore be given under container isolation, and only there:
pseudo-terminals, a readable `/proc`, and a TCP port to listen on. The program cannot name the port's number when it
binds it, and nothing outside the session reaches it: the container has no network, and the session itself still
connects to the number of its gateway's port and to no other (`agents/README.md` says what a program can do about the
number all the same). The agent's description declares what it needs (`"isolation": "container"` with
`"container": {"devices": ["pty"]}`, `{"proc": true}` or `{"listen": true}`; `agents/README.md`), and the exception is
recorded with the run and with every session that had it.

## Add your model

`-m PROVIDER/MODEL`. Providers included: `vertex`, `anthropic`, `openai`, `google`, `openrouter`, `xai`, `chatgpt`
(`./dfb providers`). A provider of your own, a self-hosted model for one, is a few lines of JSON: an address, the name
of the variable that holds the key, the interface it speaks (`docs/models.md`). Where a provider offers a model behind
another of its interfaces than the first the agent can talk, the run names the interface with the provider:
`-m vertex:openai-chat/gemini-4-neon`.

A session holds no credential. Its only network path is one local port; behind it a gateway outside the sandbox adds
the key, serves the model under test and no other, and refuses every tool the provider would run for the model (web
search and the like). So a model has no web search and no other tool of its provider, with any provider that is reached
through a gateway; `docs/models.md` says what else the gateways refuse, where the three differ, and what none of them
can see. One kind of endpoint has no gateway and is weaker: `proxy`, for a program that can only hold its key itself.
There the session has the key and its calls pass unread, so a result made that way must say so (`agents/README.md`).

## Many machines

```
./dfb fleet check --nodes nodes.toml                              # every machine: reachable, code, sandbox, cores, disk, data
./dfb fleet run -c configs/paper_casp16.toml --nodes nodes.toml   # until every run is home and verified; the same command continues
./dfb fleet status
```

A nodes file lists machines and how to reach them (`ssh`, or any command of yours; `configs/nodes.example.toml`). The
worker on a machine is `dfb run` itself, in the image or from a checkout; the scheduler places runs, or parts of runs,
where session cores are free, respects limits counted in sessions per provider and model, brings finished runs home,
verifies and merges them, and can be stopped and started again at any moment without starting anything twice
(`docs/scaling.md`). For a scheduler of your own: `./dfb fleet export -c configs/paper_casp16.toml --format slurm`.

## Reproducing the published results

| what | command |
|---|---|
| the main table (12 models, both settings, 3 runs) | `./dfb run -c configs/paper_casp16.toml` |
| the evaluator ablation | `./dfb run -c configs/paper_casp16_ablation.toml` |
| CASP12 with the data of 2016, 3 and 10 hours | `./dfb run -c configs/paper_casp12.toml` |
| the main table and the CASP12 table from the published per-unit scores, without running anything | `./dfb leaderboard results/published --evaluator geometry,physics` |
| every published run: the rows of the evaluator ablation stand among the main ones | `./dfb leaderboard results/published` |

The 72 runs of the main table recorded about $51,000 of model cost. The true sum is higher: the GPT runs, made on a
subscription, and part of the Gemini sessions recorded none.

`VERSIONS.md` lists what the published results were obtained with, and where the published runs, which were made over
several days while the code was still being corrected, differ from what this code does. With the isolation those runs
had (`--isolation sandbox`, the default) the code starts a session of the three published agent programs exactly as
the last version of the code of the published runs did (the same command line of the sandbox and of the program, the
same environment and settings files; the same task text to the letter), in a sandbox that refuses more than theirs did,
each difference listed there; its scorer gives the recorded score of every unit of every published run, and its rule
for sessions that are run again classes the published sessions as they were handled, but for one decision made by hand
and four refusals of a filter that the gateway of the day did not log (`docs/rules.md`); `tests/README.md` says how
each is checked.

## What is where

```
dfb                 the launcher: ./dfb COMMAND ...
dfbench/            the code: session.py (one sandboxed session and its trace), run.py (one run), sandbox/ (the sandbox, the
                    gateways, the relay into a session's container), container.py (one container per session), scoring/,
                    evaluators/, viewer/, report/ (leaderboard), fleet/ (many machines)
agents/             one directory per agent program
datasets/           casp16, casp12: targets, units, the lines of the task text about their data, how to get the references
prompts/            the task text: one for all
configs/            job files: the published experiments, a quick first look, an example nodes file
docker/             the two images: the benchmark's, and the one a session's container is made from
scripts/data/       getting and building the data of the open-book setting
docs/               rules.md, isolation.md, models.md, data.md, results.md, scaling.md
results/            per-unit scores of the published runs
tests/              isolation of a session, the gateways, the scorer, the rule for sessions that are run again, parity with the published runs
```

## Limits

The targets are public: CASP16 since the end of 2024, CASP12 since 2016. The databases a session can search are cut by
date; what a model remembers from its training is not, and recent models were trained on protein sequences at scale.
Results on these datasets are measurements on public targets, not blind tests. An agent and its agent program are
measured together: the same model in another program is another entry.

## Citation

```bibtex
@misc{dreamfoldingbench2026,
  title        = {Dream-Folding-Bench: Can Coding Agents Fold Proteins on Their Own?},
  author       = {Zheng, Tong and Chen, Yanshuo and Wu, Xidong and Zhang, Zheng and Wei, Ruoqiao and Guo, Meiqi and Bao, Huiwen and Liu, Rui and Liu, Yisi and Su, Hance and Yu, Kelin and Wei, Tianxin and Qu, Guannan and Cheng, Xinwu and Huang, Heng},
  year         = {2026},
  howpublished = {\url{https://github.com/google-research/dream-folding-bench}},
  note         = {GitHub repository}
}
```

## License

This project is licensed under the Apache License, Version 2.0; see [LICENSE](LICENSE).
Third-party components retain their original licenses (`vendor/3dmol/` and `third_party/tmscore/TMscore.cpp`).

Eligibility for the [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security) is determined by the [Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).
