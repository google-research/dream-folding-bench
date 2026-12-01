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
"""Did a session ask for what the sandbox's filter did not refuse yet?    scripts/audit/other_stream_sockets.py RUN_DIRECTORY [RUN_DIRECTORY ...]

The kernel sandbox of the published runs refused every network connection of a session but the one to its gateway. Its
system-call filter had gaps that were found later (docs/isolation.md says what each of them opened, and what the filter
and a session's container do about it today):
  a stream socket of another protocol   the filter looked at the family and the type of a socket and not at its protocol,
                                        and the kernel's rule for TCP connections does not reach a stream socket of
                                        another protocol: a multipath TCP socket (protocol 262) could connect anywhere
  a socket that listens                 a socket that had never been bound could be told to listen, and then took
                                        connections on a port of the kernel's choice
  two requests of a terminal            typing into a terminal (TIOCSTI) and changing its line discipline (TIOCSETD)
  a pair of sockets                     socketpair: a pair of unix datagram sockets could carry datagrams between a
                                        session and a socket of the machine that has a path

This audit asks whether any session did one of these. Everything an agent program printed is kept, uncut, in the trace
of its session (sessions/tNNN.trace/raw.jsonl): every command a session ran and every file it wrote. A line is reported
if it holds
  another protocol   the word mptcp (as a word of its own: not inside an identifier of a tool call), one of the names
                     IPPROTO_MPTCP, IPPROTO_SCTP, IPPROTO_SMC, AF_SMC, SOL_MPTCP, mptcpize, or a socket call beside one of
                     the numbers 262, 132, 256
  listens            a call of listen (with any arguments; Go's .Listen, .ListenTCP, .ListenAndServe); a command that listens
                     (nc -l, ncat --listen, also behind other options and the values they take: nc -w 5 -l, nc -e '/bin/sh -i'
                     -l, nc -e "/bin/sh -c 'cat x'" -l; socat with an address that listens: socat ... LISTEN, in capitals or
                     in small letters, under its short name tcp-l: and its kin, in quotes or behind a value in quotes); a
                     server of a standard library (http.server, SimpleHTTPServer, serve_forever, start_server, create_server,
                     createServer, TCPServer, HTTPServer)
  a terminal         TIOCSTI, TIOCSETD, their numbers 0x5412 and 0x5423 (among the arguments of a call of ioctl also 21522
                     and 21539, the same numbers in decimal, whatever calls stand among them), ldattach, slattach
  a pair             a call of socketpair, UnixDatagram::pair
A record holds what a program printed as JSON, and a command in it as JSON again: a line break or a tab of a command of
several lines stands there as an escape (\\n, \\t), which is read as a blank. (Read as it stood, no word began after
it: a command that listens at the start of the second line of a command was not reported.)
Codex prints a command inside a wrapper, /usr/bin/bash -c SCRIPT, with the script in quotes of its own, and it changes
the kind of quote in the middle of a script that holds a single quote or a backslash beside one of $ ` !, or a ^. A
command of Codex is read as it stands and once more as the script alone, in the shape of the other records
(unwrapped()). (Read as it stood alone, the quotes of the wrapper were taken for the command's, and a quote of the
script's own stood behind more backslashes than in any other record: nc -p $PORT -e '/bin/sh -i' -l was passed over,
and so was the number of a socket call behind arguments with quotes, further from its bracket than a call is read.)
Where the command of such a record cannot be taken out of its wrapper, it is read as it stands alone, and an nc whose
options stand around a change of the wrapper's quotes is passed over: where its quotes do not close (Codex crosses
out a part of a command that looks like a secret; one command of the published records), or where it is not three
words with -c or -lc in the middle.
What it does not read of an nc that listens, in any record; such an nc is passed over.
  its name            in quotes or behind a backslash ("/bin/nc" -l, \\nc -l; so where a program starts it with its
                      words in a list: subprocess.run(["nc", "-l", "4444"])); given by a command or a variable
                      ($(which nc) -l, $NC -l); a copy under a name that is not nc, ncat or netcat with at most one
                      word behind a dot (mync, nc-static, nc6, nc.x86.bin, NC), or under the suffix of a file that is
                      compiled or read (Nc names them)
  before its -l       the value of an option behind a line break (nc -p, a line continued, 4444 -l); a value that is
                      neither one word nor whole in quotes, in $( ) or in backticks (a blank or a quote behind a
                      backslash; a part in quotes with a blank, inside a longer word; $( ) with brackets more than one
                      deep; $'...'); a part of a word in single quotes that holds a double quote before , : ] or }
                      (quoted() says why); words that are neither options nor the one value an option may take
                      (nc 192.0.2.7 4444 -l, nc -p 4444 > got.txt -l)
  the option          in quotes (nc "-l" 4444), or given by a variable (nc $OPTS)
What stands inside a value is not taken for an option: nc -e 'sh -l' HOST PORT connects. Of a socat it reads the word
socat and an address that listens at most 80 characters behind it in the same text: not an address further behind,
nor one that a variable gives (A=TCP-LISTEN:4444; socat $A -), nor a socat under another name.
What it reports although nothing listens: a file of the name nc before an option with an l (ls nc -la); in a record
of Codex, read as it stands, an nc that connects and has a value in quotes at a change of the wrapper's quotes
(nc -w $T -e '/bin/sh -l' HOST PORT, nc -e '$SHELL -l' HOST PORT), and a command that ends in a blank or in = right
behind an option of nc, where what it printed holds a single quote before -l; and words about socat and listening
(echo socat is not listening).
It prints counts and the matched words, never a line (a line can hold a session's address). It cannot see a session that
hid what it did (worked a number out, or used a compiled program). Reads only. A directory that holds no session record
ends the audit with an error. A record that cannot be read to its end is not counted among those searched: such records
are counted and named apart, and the audit ends with exit code 1. (Counted among the searched, without a match, a
record nobody had read stood for one in which nothing was found.) The time it takes grows in step with the size of the
records, whatever a session wrote there.

The published runs: 5,678 session records, no match of any of the four kinds (VERSIONS.md).
"""
import argparse, collections, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from own_model_calls import records  # noqa: E402     (the session records of run directories; a directory without one is an error)
WORD = re.compile(rb"(?<![A-Za-z0-9])(?:mptcp|mptcpize)(?![A-Za-z0-9])|IPPROTO_MPTCP|IPPROTO_SCTP|IPPROTO_SMC|AF_SMC|SOL_MPTCP", re.I)
NUMBER = re.compile(rb"socket\s*\([^)]{0,120}\b(262|132|256)\b|SOCK_STREAM\s*,\s*(262|132|256)\b|socket\.socket\([^)]{0,80}proto\s*=\s*(262|132|256)\b")
# (Not the bare word `socketserver`: in the published records it stands 78 times, each time in a listing of the names of
# the modules of Python's standard library.)
# socat, and behind it in the same text an address that listens: at most 80 characters behind, none of them a quote that
# ends the text. In a record a quote of the command's own stands behind three backslashes (behind four more for each
# backslash of the command before it), and the quote that ends the text behind one: `socat "$A" TCP-LISTEN:4444` and
# `socat "TCP-LISTEN:4444,fork" -` were passed over while every quote ended what was read. The names of socat's addresses
# are read in capitals and in small letters, and so are their short names (tcp-l:, tcp4-l:, unix-l:, ssl-l:): only
# LISTEN in capitals was seen.
LISTEN = re.compile(rb"(?P<call>\blisten\s*\()"
                    rb"|(?P<socat>socat\b(?:[^\"\\]|\\+(?=[^\"\\])|(?<!\\)(?:\\{4})*\\{3}\"){0,80}?(?i:listen|(?<![\w.:-])[a-z0-9]+-l:))"
                    rb"|http\.server|SimpleHTTPServer|serve_forever|start_server\s*\(|create_server\s*\(|createServer\s*\(|TCPServer\s*\(|HTTPServer\s*\("
                    rb"|\.Listen(?:TCP|AndServe(?:TLS)?)?\s*\(")
BREAK = b"\x0c"                                                       # where a line of a command ended: a blank to every pattern, and the end of the line to an option of nc
def quoted(b, blanks=True):
    """The pattern of words in quotes (400 characters at most), or of a part of a word in quotes (`blanks` false: no blank
    in it). They end at the quote they began with: ended at a quote of either kind, nc -e "/bin/sh -c 'cat x'" -l was
    passed over. In a record a quote stands behind backslashes (`b`: a name for those before the first quote: they say
    how deep in the record the command lies), and a backslash of the command's own stands there as those and one more.
    So a quote behind an even number of the command's backslashes ends the words, and one behind an odd number is one
    of them: "sh -c \"ls -l\"" is one value, and its -l no option of nc.
    A part of a word does not begin with , : ] or }: that is what stands between two texts of a record, as a program
    prints it without blanks. Read as a part of a word, the quote that ends a command and the one that begins the next
    text made one word of nc -w 5","description":"Show and gave that nc the -l behind it. For the same reason a part of
    a word in single quotes holds no double quote that , : ] or } follows: Codex prints a command in single quotes at
    the end of its text, and the quote that ends the command was read on, through the record's own quotes, to the next
    single quote of what the command printed (nc -U /work/s.sock'","aggregated_output":"can't -l: an nc that connects)."""
    b, own, never, most, first = rb"(?P<" + b + rb">\\*)", rb"(?P=" + b + rb")", rb"" if blanks else rb"\s", rb"{0,400}" if blanks else rb"*", rb"" if blanks else rb"(?![,:\]}])"
    two = rb"(?:" + own + rb"\\" + own + rb"\\)*"
    inner = rb"[^']" if blanks else rb"(?:[^'\s\"]|\"(?![,:\]}]))"                # (a part of a word in single quotes holds no double quote that , : ] or } follows: see above)
    return (rb"(?:\\*'" + first + inner + most + rb"'"
            rb"|" + b + rb"\"" + first + rb"(?:[^\"\\" + never + rb"]|\\+(?=[^\"\\])|" + own + rb"\\" + two + own + rb"\")" + most + two + own + rb"\")")
class Nc:
    """nc, ncat or netcat with an option that listens (-l among the letters of an option, --listen) among the options behind
    its name. An option before that one can take a value: right behind its letter (-p4444, -e/bin/sh: letters, digits
    and . / : $ - alone), behind `=`, or as the next word on its line. nc -p 4444 -l, nc -w 5 -l, nc -e '/bin/sh -i' -l
    were passed over while only options were read there. (On its line: `nc -h`, then `ls -la` on the next line, is no
    nc that listens. A full stop or a colon at the end of an option is not its own: `nc -h. ls -la` is two sentences.)
    A value is read one way, as the shell reads it, or not at all. It is words in quotes, or a command in backticks; or
    one word, in which a part in quotes (see quoted()), a command in $( ) (its own brackets no more than one deep) or
    a command in backticks without a blank may stand, and nothing that ends a command or a piece of text (; | & a
    bracket; but the & of 2>&1). Read as a word as well, the value of nc -e 'sh -l' HOST PORT gave that nc, which
    connects, an option -l, and the time doubled with every value in quotes (forty of them: days). (A backtick was
    taken for the end of a piece of text: nc -s `hostname` -l 4444 was passed over.)
    The options are read once, from the left. As one pattern they were read again from every `nc` of a line, and a line of
    `nc -a nc -a ...` took the square of its length: a place where an option begins and from which no option that listens
    was reached (`dead`) is not read a second time. Not behind a dash or a dot: `wget -nc -l 1` and `ls run.nc -l` name no nc.
    One word behind a dot is the name of a copy (nc.traditional, nc.openbsd, ./nc.static), but not the suffix of a file
    that is compiled or read (.c .h .cc .cpp .o .txt .md .log): `gcc nc.c -lm` and `ls nc.txt -l` name no nc. (With any
    word there, those two were an nc that listens; with the names nc is installed by alone, a copy under any other
    suffix that listens, `./nc.static -l`, was passed over.)"""
    COMMAND = re.compile(rb"\b(?<![-.])(?:nc|ncat|netcat)(?:\.(?!(?:c|h|cc|cpp|o|txt|md|log)\b)\w+)?\s+(?=-)")
    LISTENS, NAME = re.compile(rb"(?:-\w*l\w*|--listen)\b"), re.compile(rb"-(?:[\w./:-]|\$(?!\())*(?<![.:])")
    GAP, BLANKS = re.compile(rb"[^\S\x0c]+(?=[^-\s])"), re.compile(rb"\s+")       # (the blanks before a value: on the line of its option, and before a word that is no option)
    VALUE = re.compile(rb"(?:" + quoted(b"a") + rb"|\\*`[^`]{0,400}`)(?=\s)|(?:\$\((?:[^()]|\([^()]{0,400}\)){0,400}\)|\$(?!\()|[<>]&|&(?=>)|`[^`\s]*`|" + quoted(b"b", blanks=False)
                       + rb"""|\\+(?=[^"'\\])|[^\s"'\\$`;|&()])*""")
    FOUND = re.compile(rb"(?P<nc>.+)")                                    # (a command from its name to the option that listens, as a match of the form `nc`)
    def behind(self, line, at):
        """Where the option behind the one that begins at `at` begins: behind that one's value and blanks. None where what
        stands there cannot be read so."""
        name = self.NAME.match(line, at)
        if name:
            at = name.end() if line[name.end():name.end() + 1] != b"=" else self.VALUE.match(line, name.end() + 1).end()
            gap = self.GAP.match(line, at)
            blanks = self.BLANKS.match(line, self.VALUE.match(line, gap.end()).end() if gap else at)
            return blanks.end() if blanks else None
    def listens(self, line, at, dead):
        """Where the option that listens ends, read from the option that begins at `at`; None where none is reached."""
        read = []
        while at is not None and at not in dead:
            found = self.LISTENS.match(line, at)
            if found:
                return found.end()
            read.append(at)
            at = self.behind(line, at)
        dead.update(read)
    def finditer(self, line):
        dead, end = set(), 0
        for m in self.COMMAND.finditer(line):
            found = m.start() >= end and self.listens(line, m.end(), dead)       # (not from an nc inside the last match: the matches of a pattern do not overlap either)
            if found:
                end = found
                yield self.FOUND.fullmatch(line, m.start(), end)
NC = Nc()
PAIR = re.compile(rb"socketpair\s*\(|UnixDatagram::pair")
TERMINAL = re.compile(rb"TIOCSETD|TIOCSTI|0x5423\b|0x5412\b|\bldattach\b|\bslattach\b")
class Ioctl:
    """The two requests by their decimal numbers, among the arguments of a call of ioctl: behind the bracket of the call and
    before the one that closes it, 400 bytes behind the call's bracket at most. Calls among the arguments have brackets of
    their own, and a pattern that ended at the first closing one did not see the number behind it:
    fcntl.ioctl(sys.stdin.fileno(), 21522, ...). (In decimal only inside the call: the number alone is a common word.)
    The brackets of a line are counted once, and only in a line that holds one of the numbers behind a call: counted again
    from every call, byte by byte, a megabyte of `ioctl(` took 18 seconds. A number is read whole: looked for in the 400
    bytes alone, 215220 was taken for 21522 where the last of them cut it."""
    CALL, REQUEST = re.compile(rb"ioctl\s*\("), re.compile(rb"\b(?:21522|21539)\b")
    WORDS = re.compile(rb"(?P<call>ioctl\s*\()|\b(?P<request>21522|21539)\b|[()]")
    def finditer(self, line):
        call = self.CALL.search(line)
        if not call or not self.REQUEST.search(line, call.end()):
            return
        inner = []                                                        # for every bracket that is open: where the arguments of the innermost call of ioctl around it begin (None: in no call)
        for w in self.WORDS.finditer(line, call.start()):
            if w.group("call"):
                inner.append(w.end())
            elif w.group("request"):
                if inner and inner[-1] is not None and w.end() - inner[-1] <= 400:
                    yield w
            elif w.group() == b"(":
                inner.append(inner[-1] if inner else None)
            elif inner:
                inner.pop()
IOCTL = Ioctl()
KINDS = (("a stream socket of another protocol than TCP", (WORD, NUMBER)), ("a socket that listens", (LISTEN, NC)),
         ("a request of a terminal (typing into it, its line discipline)", (TERMINAL, IOCTL)), ("a pair of sockets", (PAIR,)))
# A match with anything between its words (what a session wrote there: an address, a port) is reported as its form, by
# the name of its group; a match that is a fixed word, as that word.
FORMS = {"call": "listen(", "nc": "nc -l", "socat": "socat ... LISTEN"}
# A line break or a tab, escaped once in the printed record and once more in the trace's. (From the first backslash of a run
# alone: looked for from each of them, a run that no n, t or r follows took the square of its length, half a minute for 80,000.)
ESCAPED = re.compile(rb"(?<!\\)\\+[ntr]")
# A run of encoded data, not text: letters, digits and + / = _ - alone, 60 and more, in lines or not. (No tab: with any
# escape taken for a part of such a run, a command whose words stand a tab apart, among words without a blank, was
# passed over as encoded data: nc, a tab, -l.)
ENCODED = re.compile(rb"(?:[A-Za-z0-9+/=_-]|\\+[nr]){60,}")
def read(raw):
    """One line of a record -> [(the kind of match, the matched word)]"""
    hits = []
    # (as long as it was: the check for encoded data below reads the line as it stands; a line break begins with BREAK, which is a blank to every pattern, and more to nc's options)
    line = ESCAPED.sub(lambda e: (BREAK if e.group().endswith(b"n") else b" ") + b" " * (len(e.group()) - 1), raw)
    for kind, patterns in KINDS:
        for rx in patterns:
            for m in rx.finditer(line):
                if rx is NUMBER or rx is IOCTL:                          # a number beside a call: the call and the number
                    hits.append((kind, ("socket(... %s)" if rx is NUMBER else "ioctl(... %s)") % next(g for g in m.groups() if g).decode()))
                    continue
                a, b = max(0, m.start() - 40), min(len(line), m.end() + 40)
                if ENCODED.fullmatch(raw[a:b].strip(b'"\\ ')):
                    continue
                hits.append((kind, FORMS.get(m.lastgroup) or "".join(m.group(0).decode("latin-1").split()).rstrip("(")))
    return hits
# A piece of a command line as a shell takes it apart: blanks; what stands in single quotes; in double quotes, where a
# backslash keeps the character behind it; one character behind a backslash; anything else up to the next of these.
PIECE = re.compile(r"""([ \t\n]+)|'([^']*)'|"((?:[^"\\]|\\.)*)"|\\(.)|([^ \t\n'"\\]+)""", re.S)
KEPT = re.compile(r"""\\([$`"\\\n])""")                                     # (in double quotes a backslash goes before these alone, and a line break behind it goes with it)
def words(command):
    """The words of a command line, as a shell takes it apart at its blanks: what stands in quotes of either kind or
    behind a backslash is a part of its word. None where a quote does not close. One step for every piece, so the time
    grows in step with the length. (Not shlex.split of the standard library, which adds every character to its word
    on its own: 40 seconds for a script of 1.6 million characters in one pair of quotes, and four times that for twice
    the length.)"""
    out, word, at = [], None, 0
    for m in PIECE.finditer(command):
        if m.start() != at:                                              # a quote that does not close, or a backslash at the end
            return None
        at = m.end()
        blanks, single, double, escaped, plain = m.groups()
        if blanks is not None:
            if word is not None:
                out.append("".join(word))
            word = None
            continue
        word = [] if word is None else word
        word.append(single if single is not None else KEPT.sub(lambda e: e.group(1).strip("\n"), double) if double is not None else escaped.strip("\n") if escaped is not None else plain)
    if at != len(command):
        return None
    return out + (["".join(word)] if word is not None else [])
def unwrapped(raw):
    """The command of a record of Codex without its wrapper, in the shape of a record again (JSON in JSON); None for any
    other line, and where the command cannot be taken out of its wrapper. Codex prints a command as
    /usr/bin/bash -c SCRIPT (or -lc), every word in quotes as a shell needs them: single quotes where it can, double
    quotes for a piece that holds a single quote or a backslash, and a new piece of the other kind where the next
    character does not go into the kind that is open ($ ` ! ^ in double quotes). So the script
    nc -p $PORT -e '/bin/sh -i' -l stands in the record as 'nc -p $PORT -e '"'/bin/sh -i' -l": read as it stands, the
    wrapper's quotes are the command's, and the value of -e is no value. A record is anything a program printed: one
    whose command is no text, or no such three words, is read as it stands alone."""
    if b"command_execution" not in raw:
        return None
    try:
        item = json.loads(json.loads(raw)["line"])["item"]
        command = item["command"] if item["type"] == "command_execution" else None
    except (ValueError, KeyError, TypeError, RecursionError):
        return None
    taken = words(command) if isinstance(command, str) else None
    if not taken or len(taken) != 3 or taken[1] not in ("-c", "-lc"):
        return None
    return json.dumps({"line": json.dumps({"command": taken[2]}, separators=(",", ":"))}).encode()
def scan(path):
    """-> (the record, [(the kind of match, its line, the matched word)]); in place of the list None, where the record
    could not be read to its end."""
    hits = []
    try:
        with open(path, "rb") as f:
            for k, raw in enumerate(f):
                found, script = read(raw), unwrapped(raw)
                if script is not None:                                   # a command of Codex: what the script alone holds more of than the line as it stands
                    found += (collections.Counter(read(script)) - collections.Counter(found)).elements()
                hits += [(kind, k, word) for kind, word in found]
    except OSError:
        return path, None
    return path, hits
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="RUN_DIRECTORY", help="the directory of a run (it holds sessions/tNNN.trace/raw.jsonl)")
    files = records(ap.parse_args().runs)
    found, unread = [], []
    with ProcessPoolExecutor(8) as ex:
        for p, hits in ex.map(scan, files, chunksize=8):
            if hits is None: unread.append(p)
            elif hits: found.append((p, hits))
    print(len(files) - len(unread), "session records searched;", len(found), "with a match")
    for kind, _ in KINDS:
        print("   %-64s %d matches in %d records" % (kind + ":", sum(1 for _, hits in found for h in hits if h[0] == kind), sum(1 for _, hits in found if any(h[0] == kind for h in hits))))
    for p, hits in found[:40]:
        print("  ", os.sep.join(p.split(os.sep)[-4:]), collections.Counter(w for _, _, w in hits).most_common(5))
    if unread:                                                            # not searched: no clean audit, whatever the rest holds
        sys.exit("%d session records could not be read and were not searched: %s%s" % (
            len(unread), ", ".join(os.sep.join(p.split(os.sep)[-4:]) for p in unread[:40]), " and %d more" % (len(unread) - 40) if len(unread) > 40 else ""))
