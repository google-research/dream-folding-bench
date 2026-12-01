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
# opencode for the benchmark's images.    docker/build.sh --agents opencode
#
# Run by the build of the images (docker/Dockerfile, the stage `extra`; docker/README.md, "How an agent program gets into
# the image"): as root, with the network, on the base system with curl and tar, in a stage of which only the directory
# /opt/dfb/agents/extra/opencode is kept. It installs two programs there, side by side:
#
#   opencode 1.19.6    one file of 216 MB, the whole of the npm package of its platform (opencode-linux-x64; the package
#                      opencode-ai, which `npm install` takes, is an installer that fetches this one and copies the file).
#                      Pinned by the version and by the checksum the npm registry gives for the archive.
#   ripgrep 15.1.0     opencode's grep and glob tools run `rg`, which a session must find on its PATH. Outside a sandbox
#                      opencode would download it; a session has no network. The static build of the public release,
#                      pinned by the checksum the release publishes beside the archive.
#
# The description gives a session the directory of the two (`program_dirs`): a session may run both and reads nothing else.
# A file /dl/opencode.tgz or /dl/ripgrep.tar.gz (put into docker/context/ of the checkout that builds) is taken instead of
# its download, for a server that is gone; it must have the same checksum.
set -eu
VERSION=1.19.6
PROGRAM=/opt/dfb/agents/extra/opencode/bin/opencode
OPENCODE_URL="https://registry.npmjs.org/opencode-linux-x64/-/opencode-linux-x64-$VERSION.tgz"
OPENCODE_SHA512=494412d36deee3afb6fb03147a3d429bc5521691d477673a70ee26dabeecb9168282b7488d1d625ebede6e5df5c5bfe01f36984bae719e3d5fc51a87a73854d4
RIPGREP_VERSION=15.1.0
RIPGREP_URL="https://github.com/BurntSushi/ripgrep/releases/download/$RIPGREP_VERSION/ripgrep-$RIPGREP_VERSION-x86_64-unknown-linux-musl.tar.gz"
RIPGREP_SHA256=1c9297be4a084eea7ecaedf93eb03d058d6faae29bbc57ecdaf5063921491599

bin="$(dirname "$PROGRAM")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
fetch() {   # NAME URL: the file /dl/NAME if it is there, else the download
  if [ -f "/dl/$1" ]; then cp "/dl/$1" "$1"; else curl -fsSL --retry 3 --connect-timeout 30 --max-time 1800 -o "$1" "$2"; fi
}

fetch opencode.tgz "$OPENCODE_URL"
echo "$OPENCODE_SHA512  opencode.tgz" | sha512sum -c -
tar xzf opencode.tgz --no-same-owner package/bin/opencode
fetch ripgrep.tar.gz "$RIPGREP_URL"
echo "$RIPGREP_SHA256  ripgrep.tar.gz" | sha256sum -c -
tar xzf ripgrep.tar.gz --no-same-owner --strip-components=1 "ripgrep-$RIPGREP_VERSION-x86_64-unknown-linux-musl/rg"

mkdir -p "$bin"
install -m 755 package/bin/opencode "$PROGRAM"
install -m 755 rg "$bin/rg"
# both start, and the program is the version the description was written for
said="$("$PROGRAM" --version)"
[ "$said" = "$VERSION" ] || { echo "agents/opencode/install.sh: the program says \"$said\", not $VERSION" >&2; exit 1; }
"$bin/rg" --version | head -n 1
echo "opencode $said at $PROGRAM"
