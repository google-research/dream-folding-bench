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
"""Dream-Folding-Bench: how well does a general coding agent fold proteins, with no specialised protein folding model?

One sandboxed agent session per target; the `model.pdb` it leaves is scored against the experimental structure.
`dfb --help` lists the commands; README.md says how to run them.
"""
__version__ = "1.0.0"
