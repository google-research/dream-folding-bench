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
# Download and extract the predictioncenter.org inputs used by build_refs.py (40 MB; 150 MB unpacked).
# Usage: datasets/casp16/build/fetch_raw.sh RAW_DIR   (default /tmp/casp_dl/raw)       then: datasets/casp16/README.md
set -euo pipefail
RAW=${1:-/tmp/casp_dl/raw}
mkdir -p "$RAW" && cd "$RAW"
B=https://predictioncenter.org/download_area
# get ADDRESS [NAME]: a file is fetched beside its place (NAME.part) and gets its name when the transfer is complete; what
# is there is not fetched again. (Fetched under its own name, what a transfer that was cut left of an archive was taken
# for the file by every later run: tar failed on the same half of it each time; and half a page was read as the page.)
get() {
    local name=${2:-$(basename "$1")}
    [ -s "$name" ] || { curl -sSfL --max-time 900 -o "$name.part" "$1" && mv "$name.part" "$name"; }
}
get $B/CASP15/targets/casp15.targets.TS-domains.public_12.20.2022.tar.gz
get $B/CASP15/targets/casp15.targets.oligo.ALL_09.13.2025.tar.gz
get $B/CASP15/sequences/casp15.seq.txt
get $B/CASP15/results/tables/regular.tar.gz
get $B/CASP16/targets/casp16.targets_monomer.tgz
get $B/CASP16/targets/casp16.targets_monomer_trimmed2domains.tgz
get $B/CASP16/sequences/casp16.T1.seq.txt
get $B/CASP16/results/tables/CASP16_prot_domains.scores.csv
for e in casp15 casp16; do
  get "https://predictioncenter.org/$e/domains_summary.cgi" ${e}_domains_summary.html
  get "https://predictioncenter.org/$e/docs.cgi?view=groupsbyname" ${e}_groups.html
  get "https://predictioncenter.org/$e/zscores_final.cgi" ${e}_zscores.html
done
mkdir -p x_casp15 c15oligo c16mono c16dom x_regular
tar xzf casp15.targets.TS-domains.public_12.20.2022.tar.gz -C x_casp15
tar xzf casp15.targets.oligo.ALL_09.13.2025.tar.gz -C c15oligo
tar xzf casp16.targets_monomer.tgz -C c16mono
tar xzf casp16.targets_monomer_trimmed2domains.tgz -C c16dom
tar xzf regular.tar.gz -C x_regular
echo "done: $RAW"
