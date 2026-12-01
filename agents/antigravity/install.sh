#!/bin/sh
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
# The Antigravity CLI for the benchmark's images.    docker/build.sh --agents antigravity
#
# Run by the build of the images (docker/Dockerfile, the stage `extra`; docker/README.md, "How an agent program gets into
# the image"): as root, with the network, on the base system with curl and tar, in a stage of which only the directory
# /opt/dfb/agents/extra/antigravity is kept.
#
#   Antigravity CLI 1.5.18    one file of 281 MB (`antigravity` in the archive, installed as `agy`), from the vendor's public
#                             storage; no account and no key is asked for. Pinned by the address, which names the build,
#                             and by the checksum the vendor's own installer checks (it reads the address and the checksum
#                             from the release manifest of the program's updater; both are written down here, so that the
#                             image holds this version and not the newest).
#
# A file /dl/antigravity-cli.tar.gz (put into docker/context/ of the checkout that builds) is taken instead of the
# download, for a server that is gone; it must have the same checksum.
set -eu
VERSION=1.5.18
PROGRAM=/opt/dfb/agents/extra/antigravity/bin/agy
URL="https://storage.googleapis.com/antigravity-public/antigravity-cli/$VERSION-6386224290725888/linux-x64/cli_linux_x64.tar.gz"
SHA512=ef379ec869719112f696e8c7cfddf776618712e58fc38e53df80801d6528abb4677782c7c8778f9c09c9123fa44c2c32675d228c06f2a8f7a8f4214e75f5bb26
PROGRAM_SHA256=7c96ad8c944c1a8d195ca34d2041a3d74d5166c96662b52183b748a3c455d52f

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
if [ -f /dl/antigravity-cli.tar.gz ]; then cp /dl/antigravity-cli.tar.gz cli.tar.gz; else curl -fsSL --retry 3 --connect-timeout 30 --max-time 1800 -o cli.tar.gz "$URL"; fi
echo "$SHA512  cli.tar.gz" | sha512sum -c -
tar xzf cli.tar.gz --no-same-owner antigravity

mkdir -p "$(dirname "$PROGRAM")"
install -m 755 antigravity "$PROGRAM"
# It starts and is the version the description was written for. The program keeps itself up to date where it may write its
# own directory, as here: its updater is switched off for the question (the one value it takes for that), and the file is
# compared afterwards with the one that was unpacked.
said="$(AGY_CLI_DISABLE_AUTO_UPDATE=true "$PROGRAM" --version)"
[ "$said" = "$VERSION" ] || { echo "agents/antigravity/install.sh: the program says \"$said\", not $VERSION" >&2; exit 1; }
echo "$PROGRAM_SHA256  $PROGRAM" | sha256sum -c -
echo "Antigravity CLI $said at $PROGRAM"
