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
"""The task text: ONE text for every agent program, model, dataset and setting (prompts/fold.md; prompts/README.md).

    text = task_text("casp16", "open-book", ["geometry", "physics"])      # before a target is filled in
    checksum(text)                                                        # stored with every run (run.json `prompt_md5`)
    fill(text, record, minutes, cores)                                    # the text one session gets

Only one block differs: the lines that say which data the session has. They come from the dataset
(`datasets/<name>/resources_<setting>.md`) and, where the dataset has none for a setting, from `prompts/`. A run with
evaluators has one more line. Everything else is the same to the letter, and the checksum of the text is stored with every
run: runs with different task texts are not put side by side without saying so.
"""
import hashlib
import os

from . import config as C
from . import datasets


def _read(path):
    with open(path) as f:
        return f.read()


def resources(dataset, setting):
    """The lines about the data of a setting: the dataset's own, else the benchmark's."""
    if setting not in datasets.SETTINGS:
        raise SystemExit(f"no setting {setting!r}: there are {', '.join(datasets.SETTINGS)}")
    own = os.path.join(datasets.directory(dataset), f"resources_{setting}.md")
    for p in (own, os.path.join(C.PROMPTS, f"resources_{setting}.md")):
        if os.path.isfile(p):
            return _read(p)
    # (the file by the place where it was looked for: a dataset given by its path is no directory under datasets/)
    raise SystemExit(f"the dataset {dataset} has no task text for the setting {setting} ({own})")


def task_text(dataset, setting, evaluators=()):
    line = ""
    if evaluators:
        slow = sum(1 for n in evaluators if n != "geometry")                       # physics and rosetta relax the model: about 2 minutes each
        line = ("- `evaluate/evaluate.py FILE.pdb` reports on a model: " + "; ".join(f"{n}: {C.EVALUATORS[n]['about']}" for n in evaluators)
                + ". These reports know nothing of the true structure of this protein: they say whether a model is well formed and plausible, not whether it is right. "
                + f"A call takes {'a few seconds' if not slow else f'up to about {2 * slow} minutes'}; every report is also kept in `evaluations/`.\n")
    return _read(os.path.join(C.PROMPTS, "fold.md")).replace("{RESOURCES}", resources(dataset, setting).rstrip("\n")).replace("{EVALUATORS}", line)


def checksum(text):
    return hashlib.md5(text.encode()).hexdigest()


def fill(text, rec, minutes, cores):
    """The text of one session: the target's sequence, its length, its release date, the cores and the minutes filled in."""
    seq = rec["sequence"]
    for k, v in dict(SEQUENCE=seq, L=len(seq), CUTOFF=rec["release_date"], CORES=cores, MINUTES=f"{minutes:g}").items():
        text = text.replace("{" + k + "}", str(v))
    return text
