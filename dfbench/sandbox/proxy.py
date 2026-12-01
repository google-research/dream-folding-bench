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
"""A forward proxy that lets a sandboxed session reach the hosts of its own model provider and nothing else.

    proxy.py --port-file FILE --allow host1,host2 [--log FILE]

Only `CONNECT host:443` to a host on the allow list (or a subdomain of one) is served; everything else gets 403. The
session's sandbox may connect to this proxy's port only, so a folding agent cannot look anything up on the internet.
The log has a line for every request: `REFUSED METHOD ADDRESS`, `error WHAT`, and `SECONDSs CONNECT HOST:443 N bytes`
when a connection that was served has ended; at most LINES lines a minute, and one line that counts what came beyond.
A line has LONGEST plain characters at most after its time.
"""
import argparse
import asyncio
import os
import signal
import time

LINES = 600                                          # ADDED after the published runs: lines a minute the log takes; what comes beyond is counted in one line (log())
LONGEST = 330                                        # ADDED after the published runs: characters a line takes after its time, plain ones (log()): 340 bytes a line


async def pipe(r, w, count):
    try:
        while True:
            data = await r.read(65536)
            if not data:
                break
            count[0] += len(data)
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError, OSError):
        pass
    finally:
        try:
            w.close()
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port-file", required=True)
    ap.add_argument("--allow", required=True)
    ap.add_argument("--log")
    a = ap.parse_args()
    allow = [h.strip().lower() for h in a.allow.split(",") if h.strip()]

    quiet = {"minute": None, "n": 0, "more": 0}      # ADDED after the published runs: the lines of the minute under way, and how many of them were not written

    def log(text):
        # CHANGED after the published runs: at most LINES lines a minute. What comes beyond is counted, and one line says how
        # many when the minute is over: with the next line that is written, or when the proxy is told to end (text None).
        # Every request was a line, and a session can ask thousands of times a second: one process made the log grow by
        # 3,000 lines a second, 5 GB in three hours, where a file of the session's own ends at 0.5 GB. A connection that is
        # served counts like a request that is refused: to a host of the list it costs a session as little.
        # And a line has an end, whatever it says: LONGEST plain characters after its time. An `error` line says what
        # Python said of a failure, and under Python 3.14 the error of a name that cannot be looked up repeats the name
        # (under 3.11 and 3.12 it names none), which the session chooses: 60 KB in one line for a name of 60,000 letters,
        # twice that where they are no ASCII. (A line of a request holds two cut words of the session at most, and is
        # shorter and plain: plain().)
        if not a.log:
            return
        now, minute, lines = time.strftime("%H:%M:%S "), int(time.time() // 60), []
        if quiet["more"] and (text is None or minute != quiet["minute"]):
            lines.append(f"{now}({quiet['more']} more requests in one minute are not listed)")
            quiet["more"] = 0
        if text is not None:
            if minute != quiet["minute"]:
                quiet.update(minute=minute, n=0)
            quiet["n"] += 1
            if quiet["n"] <= LINES:
                lines.append(now + "".join(c if " " <= c <= "~" else "_" for c in text[:LONGEST]))
            else:
                quiet["more"] += 1
        if lines:
            with open(a.log, "a") as f:
                f.write("\n".join(lines) + "\n")

    def plain(word):                                 # ADDED after the published runs: a word of the session as the log takes it. A line break in a
        return "".join(c if "!" <= c <= "~" else "_" for c in word[:160])      # method or an address would begin a line of the session's own there

    async def serve(reader, writer):
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)
            method, target = head.split(b"\r\n", 1)[0].decode("latin1").split(" ")[:2]
            host, _, port = target.rpartition(":")
            host = host.lower().strip("[]")
            ok = method == "CONNECT" and port == "443" and any(host == h or host.endswith("." + h) for h in allow)
            if not ok:
                log(f"REFUSED {plain(method)} {plain(target)}")
                writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                await writer.drain()
                writer.close()
                return
            up_r, up_w = await asyncio.open_connection(host, 443)
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            await writer.drain()
            n = [0]
            t0 = time.time()
            await asyncio.gather(pipe(reader, up_w, n), pipe(up_r, writer, n))
            log(f"{time.time() - t0:7.1f}s CONNECT {plain(target)} {n[0]} bytes")
        except Exception as ex:
            log(f"error {ex!r}")
            try:
                writer.close()
            except OSError:
                pass

    def ended():                                     # ADDED after the published runs: told to end (its supervisor's SIGTERM), the proxy first says what its
        try:                                         # last minute left unlisted, and then ends of that signal, as it always did
            log(None)
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)

    async def run():
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, ended)
        with open(a.port_file, "w") as f:
            f.write(str(server.sockets[0].getsockname()[1]))
        async with server:
            await server.serve_forever()

    asyncio.run(run())


if __name__ == "__main__":
    main()
