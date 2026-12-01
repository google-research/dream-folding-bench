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
"""`python -m dfbench ...` (what the launcher `dfb` runs), and the command `dfb` of an installed package (pyproject.toml).

Before the command line is loaded, three things are looked at, and each is answered with one sentence instead of an
error from somewhere in the code: is this Python new enough to read the code, has the package its checkout beside it,
has this Python the scorer's libraries. This file is written so that an old Python can read it (no f-string)."""
import os
import sys

PYTHON = (3, 11)                         # the oldest Python the code is written for (requires-python in pyproject.toml)


def _new_enough():
    """An older Python stopped at the first line it could not read, with a SyntaxError and the name of a file."""
    if sys.version_info[:2] < PYTHON:
        sys.exit("Dream-Folding-Bench needs Python %d.%d or newer; this is Python %d.%d (%s). Name a newer one: DFB_PYTHON=/path/to/python3 ./dfb ..."
                 % (PYTHON[0], PYTHON[1], sys.version_info[0], sys.version_info[1], sys.executable))


def _with_its_checkout():
    """The agent descriptions, the datasets and the task text are read from the checkout, beside the package. Installed
    without it (`pip install .`: a wheel holds the package alone), `dfb agents` and `dfb datasets` listed nothing and a
    run ended in an error about a file in site-packages."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lacking = [n for n in ("agents", "datasets", "prompts") if not os.path.isdir(os.path.join(root, n))]
    if lacking:
        sys.exit("this dfb is installed without its checkout: %s has no %s, and the benchmark reads them from beside its code. "
                 "Install it from a checkout with `pip install -e .`, or run ./dfb there." % (root, ", ".join(n + "/" for n in lacking)))


def _python_with_scorer_libraries():
    """The scorer needs numpy and scipy. If this Python has none and the Python of the sessions is on the machine (it has
    both), go on with that one: the benchmark then needs nothing installed besides what a session needs anyway."""
    if os.environ.get("DFB_REEXEC") or (sys.argv[1:2] == ["--docker"]):
        return
    try:
        import numpy, scipy  # noqa: F401,E401
        return
    except ImportError:
        pass
    from . import config as C
    py = os.path.join(C.RUNTIME, "bin", "python")
    if os.path.isfile(py) and os.path.abspath(sys.prefix) != os.path.abspath(C.RUNTIME):      # (a venv's python is a link to the system's: compare the environments)
        # The other Python is told where the package lies. The launcher ./dfb says so in PYTHONPATH; the command `dfb` of
        # an installed package says it nowhere, and the other Python ended with `No module named dfbench`.
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.pathsep.join(x for x in (root, os.environ.get("PYTHONPATH")) if x)
        os.execve(py, [py, "-m", "dfbench", *sys.argv[1:]], dict(os.environ, DFB_REEXEC="1", PYTHONPATH=path))


def main():
    _new_enough()
    _with_its_checkout()
    _python_with_scorer_libraries()
    from .cli import main as command_line
    return command_line()


if __name__ == "__main__":
    sys.exit(main())
