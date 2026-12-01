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
"""pytest's settings for the tests of the benchmark. tests/README.md says what each file checks and what it needs.

    python -m pytest                                          everything that needs no model and no earlier results (about forty minutes)
    DFB_EARLIER_RUNS=DIR python -m pytest tests/parity        the recorded scores of published runs, with this code's scorer
    DFB_E2E=1 python -m pytest tests/e2e -s                   real sessions with real models (costs money; each once)

Given in the checkout, the first runs the three places where tests lie (pyproject.toml names them): tests/, and the
tests beside the data scripts and beside the files of the image. Every test file also runs by itself:
`python tests/test_run.py [WORD ...]`. What the tests share is in tests/support.py; nothing is imported from this file.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.dirname(HERE)):                                # tests/ (support.py) and the checkout (dfbench), also for the files in tests/*/
    if _p not in sys.path:
        sys.path.insert(0, _p)


def pytest_report_header(config):
    """What this machine lets the tests do, said once at the top instead of in every skipped test (support.machine():
    the sandbox, the scorer, the reference structures, Docker with the session image, the earlier runs and code)."""
    import support as T
    return [f"dfb tests write under {T.base()}"] + [f"dfb {need}: {words}" for need, here, words in T.machine()]
