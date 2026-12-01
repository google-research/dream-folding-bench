#!/usr/bin/env python3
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
"""Is anything of a person or a machine in what this repository would publish?

    scripts/check_private.py [--word WORD ...]

Every path git holds (and every path it would take: untracked, not ignored) is searched for what `dfb publish` takes
out of run records and looks for (dfbench/publish.py): a home directory wherever it lies (also right after a letter, a
digit or a dot, where it may as well be the end of a relative path: `-I/home/NAME`, an escaped line break before it), a
cloud project in a resource name, a host name of a cloud's internal network, an e-mail address, and the names of THIS
machine and account; --word adds names of your own (other machines the work was done on). Searched is what git
publishes of a path: its name, the lines of a file, and of a link the place it points to (not what lies there). In a
copy that is no checkout: every path that .gitignore does not name. The made-up examples of the documents and tests,
and a session's own directory as a run names it (`tNNN.private/home`), are known here and passed over (of addresses
that stand right behind each other, only where every one is an example). Exit code 1 if anything is found; every place
is printed.

In the records of runs one more thing is looked for: the words by which whoever made the runs speaks of the person
they made them for (`owner` or `user` after `the`; publish.VOICE). Only in the notes written about a run after it was
made (the texts under `why` and `note` in a repairs.jsonl, reruns.json, rescored.jsonl or run.json, wherever such a file
lies: results/published), not in documents, code or descriptions, where the same words name whoever uses a program.
`dfb publish --reword OLD NEW` makes a copy with other words in their place.

Run it before every push. It finds names it is told and forms it knows; it does not replace reading the difference.
"""
import argparse
import fnmatch
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dfbench import publish as P  # noqa: E402

# made-up people, places and addresses that the documents and the tests use as examples
EXAMPLES = re.compile(r"/(?:home|Users)/(?:alice|bob|you|examiner|jdoe|someone|nodeaccount|NAME|USER|user|me|of|c|written\.txt)(?![A-Za-z0-9_.-])|/root(?![A-Za-z0-9_.-])"
                      r"|(?:@(?:[A-Za-z0-9-]+\.)*example\.(?:com|org|net)|@uni-example\.de|@users\.noreply\.github\.com)(?![A-Za-z0-9.-])|^git@github\.com$|^noreply@anthropic\.com$"
                      r"|^projects/(?:p|PROJECT|NAME|test-project|another-project|made-up|the-(?:[a-z]+-)*project(?:-[a-z]+)*|acme-42|<[a-z]+>|-+)$|\.c\.acme-42\.internal$"
                      r"|^NAME\.internal$|^metadata\.google\.internal$")
VENDORED = ("dfbench/scoring/tmscore/", "vendor/")                       # other people's code, with their own notices and addresses


def made_up(hit):
    """Is what was found one of the made-up examples? Addresses that stand right behind each other are ONE match of the
    search (publish.MAIL takes them together), and such a match is an example only if every address of it is one: with
    the examples taken out of it, no `@` is left. (Asked of the match as a whole, a real address went through unseen
    with an example address right behind it, or right before it.) An example's domain ends where its name ends: read
    without that end, `@example.com` was taken out of an address at `example.community` or `example.com.corp.org`, and
    out of an example with a real address behind a point: the search takes the local part of the real one for the end
    of the example's domain, and the real one's `@` is not in the match. So two example addresses joined by a point
    are reported too: the safe side. The two addresses of no person that are known here are known whole, from their
    first character to their last: known by its beginning alone (`noreply@`), the second was taken out of any address
    that began so, at any domain, and with it a real address behind a point went through unseen."""
    return "@" not in EXAMPLES.sub("", hit) if "@" in hit else bool(EXAMPLES.search(hit))


def ignores():
    """The lines of .gitignore -> [(pattern, for directories only?, from the top?)], of the forms this repository's file
    has: a name, with wildcards or without, at any depth; a path, which counts from the top (also a name with a slash
    before it). A final slash means directories only: as git has it, a link of that name is then not ignored."""
    try:
        with open(os.path.join(ROOT, ".gitignore")) as f:
            lines = [x.strip() for x in f]
    except OSError:
        return []
    return [(x.strip("/"), x.endswith("/"), "/" in x.rstrip("/")) for x in lines if x and not x.startswith(("#", "!"))]


def files():
    """Every path git holds or would take, relative to the repository. A link is one path, whatever it leads to."""
    try:
        out = subprocess.run(["git", "-C", ROOT, "ls-files", "-z", "--cached", "--others", "--exclude-standard"], capture_output=True, check=True).stdout
        return [f for f in out.decode().split("\0") if f]
    except (OSError, subprocess.CalledProcessError):                    # not a checkout (an unpacked archive): everything but what .gitignore names
        rules, out = ignores(), []

        def ignored(path, is_dir):
            # A path pattern is matched part by part, as git matches it: a `*` does not reach over a `/`. (Matched as one
            # word, `/datasets/*/references` also passed over a directory `references` further down, which git would publish.)
            parts = path.split("/")
            return any((is_dir or not dirs) and (len(parts) == pattern.count("/") + 1 and all(map(fnmatch.fnmatchcase, parts, pattern.split("/"))) if top
                                                 else fnmatch.fnmatchcase(parts[-1], pattern)) for pattern, dirs, top in rules)

        for dp, dn, fs in os.walk(ROOT):
            rel = "" if dp == ROOT else os.path.relpath(dp, ROOT) + "/"
            links = [d for d in dn if os.path.islink(os.path.join(dp, d))]
            dn[:] = [d for d in dn if d not in links and d != ".git" and not ignored(rel + d, True)]
            out += [rel + f for f in fs + links if not ignored(rel + f, False)]
        return sorted(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--word", action="append", default=[], help="a name that must not be in the repository (may be given more than once)")
    a = ap.parse_args(argv)
    words = sorted(set(P.names_of_this_machine()) | set(a.word))
    look = re.compile("|".join([P.HOME, P.HOME_ANYWHERE, P.PROJECT, P.HOST, P.MAIL] + [r"(?<![A-Za-z0-9])" + re.escape(w) + r"(?![A-Za-z0-9])" for w in words]))
    found = 0
    for name in files():
        if name.startswith(VENDORED):
            continue
        path = os.path.join(ROOT, name)
        # What git publishes of a path: its name, and of a link the place it points to. (Opened, a link gave what lies there,
        # or nothing where it leads to a directory or nowhere: a link into a home directory went through unseen.)
        texts = [("its name holds", name)]
        if os.path.islink(path):
            texts.append(("the link leads to", os.readlink(path)))
        else:
            try:
                with open(path, "rb") as f:
                    data = f.read()
            except OSError:
                data = b""
            if b"\0" not in data[:4096]:                                 # (else a program or a picture, not a text)
                texts += enumerate(data.decode("utf-8", "replace").split("\n"), 1)
        for k, line in texts:
            for m in look.finditer(line):
                hit = m.group(0)
                if made_up(hit) or (hit.startswith("/") and (EXAMPLES.search(line[m.start():m.end() + 1]) or line[:m.start()].endswith(("<private>", ".private")))):
                    continue                                             # (<private>/home, tNNN.private/home: a session's own directory, as `dfb publish` and a run name it)
                found += 1
                print(f"{name}:{k}: {hit}" if isinstance(k, int) else f"{name}: {k} {hit}")
        if not os.path.islink(path):                                     # the notes of a run: how those who made it speak among themselves (see the top)
            for k, words in P.voiced(path):
                found += 1
                print(f"{name}:{k}: {words}" if k else f"{name}: a note holds {words}")
    print(f"{found} places look private" if found else f"nothing of what is looked for was found ({len(words)} names of this machine and account, and the four forms; "
          f"in the notes of runs {' and '.join('`' + w + '`' for w in P.VOICE)})")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
