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
"""The same runs on many machines.    dfb fleet run -c JOBS.toml --nodes NODES.toml        (docs/scaling.md is the manual)

A scheduler on one machine ("home") sends runs to other machines ("nodes"), watches them, brings the finished ones home,
checks them and puts the parts of split runs together. The worker on a node is `dfb run ...` itself: it continues a run
that was interrupted and keeps the cores of its machine apart, so the scheduler only decides where a run goes.

    nodes.py       the nodes file: the machines, how each is reached, the limits that hold over all of them
    remote.py      one shell command on a node, with a time limit; the command lines that start, watch, stop and pack a run there
    nodeside.py    what runs ON a node: `dfb node-status` (a run's state, from its own files) and `dfb node-stop`
    place.py       where a run goes: room on the nodes, limits counted in sessions, splitting a run into parts (no machine is asked here)
    state.py       the scheduler's directory: state.json, the events log, the lock that allows one scheduler
    collect.py     bringing a finished run home: pack, checksum, copy, compare, unpack beside what is there, count the units
    setup.py       this checkout brought to the native nodes (`dfb fleet setup`): packed from what git holds, sent through the nodes' own lines
    scheduler.py   the rounds: ask the nodes, judge what they say, collect, merge, place, start
    export.py      the same runs as a shell script or an sbatch array, for people with a scheduler of their own
    cli.py         the commands
"""
