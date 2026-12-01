#!/bin/bash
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
# Build the official TMscore program (Zhang and Skolnick) used by scoring/score.py.
set -e
cd "$(dirname "$0")"
mkdir -p bin
command -v g++ >/dev/null || { echo "a C++ compiler (g++) is needed to build TMscore"; exit 1; }
g++ -static -O3 -ffast-math -o bin/TMscore ../../third_party/tmscore/TMscore.cpp -lm 2>/dev/null || g++ -O3 -ffast-math -o bin/TMscore ../../third_party/tmscore/TMscore.cpp -lm
echo "built $(pwd)/bin/TMscore"
