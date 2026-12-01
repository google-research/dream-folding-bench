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
"""A docker command that does not reach Docker at all (the daemon is away for a while; sudo asks for a password): no
container was made, so there was no session: it is recorded as not started (the rule `silent` of session._not_started),
its target stays undone and the next start of the run begins it. Needs nothing for the made-up records; Docker and the
session image for the sessions (skipped with the reason without them)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402
import test_session_container as SC  # noqa: E402

from dfbench import container, session  # noqa: E402

SANDBOX = "/opt/dfb/tools/llsandbox.py"
SUDO = "sudo: a password is required"
AWAY = "docker: Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?"


def test_what_shows_that_the_docker_command_did_not_reach_docker():
    """Made-up records: the command ended with an error, and Docker did not answer when it was asked how the container
    ended. Not without a container, not where Docker answered, not with the exit code 0 or a signal, and not where the
    session took its time or its gateway saw a call."""
    says = session._not_started
    answered = dict(exit_code=1, killed=[], out_of_memory=False)
    assert says(1, [SUDO + "\n"], 0, SANDBOX, None, None, silent=True) == \
        f"the docker command of the session ended with exit code 1, and Docker did not answer when it was asked how the session's container ended: {SUDO}"
    got = says(125, [AWAY + "\n", "\n", "Run 'docker run --help' for more information\n"], 0, SANDBOX, None, None, silent=True)
    assert got and "exit code 125" in got and got.endswith(AWAY), got
    assert says(127, [], 0, SANDBOX, None, None, silent=True).endswith("it said nothing")
    assert says(1, [SUDO + "\n"], 0, SANDBOX, None, None) is None, "without a container the line is a program's own"
    assert says(1, [SUDO + "\n"], 0, SANDBOX, answered, None) is None, "Docker answered: a container ran, and its program ended with 1"
    assert says(1, [SUDO + "\n"], 0, SANDBOX, None, lambda: False, silent=True) is None, "a session that took its time, or whose gateway saw a call, ran a program"
    for code in (0, -9, -15, None):
        assert says(code, [SUDO + "\n"], 0, SANDBOX, None, None, silent=True) is None, f"exit code {code}"


def test_a_session_whose_docker_command_does_not_reach_docker_was_not_started():
    """Real sessions of the container way whose docker command fails as it does where Docker is away (the daemon is not
    there; sudo asks for a password), with no answer to the question how the container ended. Each stood as a session
    that ended: from outside (and after one more try of the same kind at zero for good), or, with sudo's exit code 1,
    as the agent's own failure. A session that took its time before its command ended so has run."""
    SC.needs_containers()
    d, lab = T.scratch("session_docker_away"), SC.label("docker_away")
    command, ended = container.command, container.ended

    def fails(words, code, wait=0):
        def made(*a, **kw):
            command(*a, **kw)                                            # (checked as ever)
            return ["/bin/sh", "-c", f"sleep {wait}; echo {words!r} >&2; exit {code}"]
        return made

    try:
        container.ended = lambda *a, **kw: None                         # Docker does not answer
        for k, (words, code) in enumerate(((SUDO, 1), (AWAY, 125))):
            container.command = fails(words, code)
            res, lines, wd = SC.contained(d, SC.program(d, f"away{k}"), "print('I work.')", lab, who=f"t{k:03d}")
            assert lines == [words] and (res["stop"], res["ok"], res["exit_code"], res["turns"]) == ("not started", False, code, 0), f"taken for a session that ended: {res}"
            assert "Docker did not answer" in res["not_started"] and words in res["not_started"] and "ended_from_outside" not in res, res
            assert sorted(os.listdir(wd)) == sorted(x for x in os.listdir(wd) if os.path.islink(os.path.join(wd, x))), "no program wrote anything"
        # ... and one whose command ended so after the session had taken its time: nobody knows that nothing ran
        keep, session.SOON = session.SOON, 2
        try:
            for k, (words, code) in enumerate(((SUDO, 1), (AWAY, 125)), 2):
                container.command = fails(words, code, wait=4)
                res, lines, wd = SC.contained(d, SC.program(d, f"away{k}"), "print('I work.')", lab, who=f"t{k:03d}")
                assert res["stop"] == "no closing record" and "not_started" not in res and ("ended_from_outside" in res) == (code == 125), f"({code}) {res}"
        finally:
            session.SOON = keep
    finally:
        container.command, container.ended = command, ended


if __name__ == "__main__":
    T.main(globals())
