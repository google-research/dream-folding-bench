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
"""Where a run goes. The rules of the fleet as functions of plain data: nothing here asks a machine, so every rule can be
tried with made-up nodes and runs (tests/test_fleet.py does).

    decisions, waits = place(queue, nodes, limits, placed, clocks, now)

WHAT IS PLACED. A part: what one worker makes on one node. It is a whole run, or one of the parts a run was split into
(`dfb run --shard I/N`). part = {"name", "spec": the run description (jobs.py), "targets": how many it folds,
"avoid": nodes where its start failed, "prefer": the node that holds its files from an earlier start and takes runs,
"holds": whether sessions of it were made there (default: yes), "env": the settings an earlier start gave its worker
(the endpoint chosen for it then), "made": {node: the settings its files on that node were made with}, "largest": the
session cores of the largest node there is}.

ROOM. A session has one physical core. A node = {"name", "capacity": its session cores, "free": how many of them nobody
holds, "free_gb", "min_free_gb", "can": {kind of run: what such a run lacks there}, "no_container": what the node lacks for
a run with container isolation, where the nodes file itself says that it takes none}. A part takes `sessions` cores for as
long as it runs: its run's `n_concurrent`, else one for each of its targets, at most the node's capacity. The worker is
started with exactly that number (`--n-concurrent`), so what is counted here is what can happen there. A part goes to a
node that has that many cores free; among those to the one where it gets the most; then, a run that needs no container,
to one that can make none (the nodes that can stay free for the runs that need them); then to the one it fills best.

BACK TO ITS FILES. A part that was started before (stopped, failed, broken off) goes to the node that holds what it
made (`prefer`), where its worker continues with the targets not yet scored, and it WAITS for room there: on another
node it would start from nothing and fold a second time what it has scored. It goes elsewhere only when that node is
out of the nodes file or set aside there (the scheduler then names no `prefer`), when a start failed there, or when
the node lacks what the run needs. A part of which no session was made there (`holds` is false) has nothing to lose:
it goes there first when there is room, and does not wait. Back on its node a part takes what that node has, also where
it asks for more and a larger node has joined since; and it keeps the endpoint it had there, or none (below). On another
node, where it starts from nothing, the endpoint its job file names holds again (settings). A node that holds files of
the part from a start before the last (`made`) is no such other node: there too it continues, at the endpoint those
files were made at.

LIMITS, counted in sessions. limit = {"name", "provider" / "model" / "agent": patterns the run must match, "max_sessions",
"start_gap", "endpoints": [{variable: value}, ...]}. The sessions of a part count against every limit its run matches, and
a part starts only when all of them have room for all of its sessions (a part is never started with fewer: a worker cannot
grow later). A limit with endpoints has `max_sessions` for each of them; a run whose own environment names none is given
the one with the fewest sessions under way, and keeps it (`env`): the files of a run are made at one endpoint, and a
worker that is given another refuses to continue them. So a part that goes back to files made at none (the limit had no
endpoints then) is given none, and counts apart from the endpoints. `start_gap`: the worker starts its sessions that many
seconds apart (its run's own gap where it has one, else the largest of its limits': start_gap), and the next run under
the same limit starts when those starts are over, counted with the gap the worker was given and with no less than the
limit's own. Nothing here changes a limit by what is observed.

SPLITTING. A run is split when it asks for more sessions at a time than any one node has cores: `n_concurrent` larger than
every node, or `split` (then it asks for all its targets at once). The fewest parts that fit; parts are alike in size.
"""
import fnmatch
import json
import math

from .. import agents


def agent_name(agent):
    """The name of an agent given by name or by the path of its description: the name its run records (agents.name_of, the
    one rule for it). With a rule of its own here, a description in a file `myagent.json` went by the name of its
    directory, and one given as `.` by `.`: a limit's `agent` pattern did not match the run, and a run that came home
    was refused as another test."""
    return agents.name_of(str(agent))


CONTAINER = "container"                              # the isolation that needs Docker on a node (the other is "sandbox": run.ISOLATIONS)


def isolation(spec):
    """How the sessions of a run are kept apart: "sandbox", or "container" (a container of its own for every session,
    which the worker starts through the Docker of its node). A description that names no way (one made before there was
    a choice) is counted as "sandbox": its worker is told nothing, and uses its machine's setting, which is the sandbox
    unless that machine says otherwise."""
    return str(spec.get("isolation") or "sandbox")


PROVIDER = "provider="                               # the word of a kind that names the run's provider: "provider=vertex", "provider=vertex:openai-chat"


def kind(spec):
    """What a run needs of a machine, as a node is asked about it (nodeside.lacking): [dataset, setting, agent, [evaluators]],
    and further words. "container" for a run with container isolation: such a run needs Docker and the session image
    there besides. Then "provider=NAME" for a run that names its provider: the node must hold that provider's credentials
    (a run that names none takes the first provider its node has credentials for; the node is asked for that). A word
    stands only where it holds: what a node said about a kind without it stays under its key. ("container" stays the
    fifth word: a node whose code is of before the providers were asked about reads the kind as it did.)"""
    words = ([CONTAINER] if isolation(spec) == CONTAINER else []) + ([PROVIDER + str(spec["provider"])] if spec.get("provider") else [])
    return [spec["dataset"], spec["setting"], spec["agent"], list(spec["evaluators"])] + words


def kind_key(k):
    return json.dumps(k)


def provider_of(k):
    """The provider a kind names ("vertex", "vertex:openai-chat"); None for a kind that names none."""
    return next((w[len(PROVIDER):] for w in k[4:] if isinstance(w, str) and w.startswith(PROVIDER)), None)


def closed(node):
    """Does a node take no run with container isolation, as far as is known? Its nodes file says so (`no_container`), or it
    was asked about such runs and lacks something for every kind of them it was asked about. (A node that was never
    asked is not counted: then no such run has waited.)"""
    if node.get("no_container"):
        return True
    said = []
    for key, lacks in node["can"].items():
        try:
            if CONTAINER in json.loads(key)[4:]:
                said.append(lacks)
        except (ValueError, TypeError):
            pass
    return bool(said) and all(said)


def matches(limit, spec):
    """Does a limit hold for this run? Every key the limit names must match (shell patterns: claude-*). A run that names no
    provider is counted under every provider: the node chooses it, and a limit that is not counted is not a limit. A run
    that names the interface it uses with its provider ("vertex:openai-chat") is counted under the provider: the limit is
    the provider's, whatever interface the calls go through."""
    for key in ("provider", "model", "agent"):
        pattern = limit.get(key)
        if not pattern:
            continue
        value = agent_name(spec["agent"]) if key == "agent" else spec.get(key)
        if value is None:
            if key == "provider":
                continue
            return False
        if key == "provider":
            value = str(value).partition(":")[0]
        if not fnmatch.fnmatchcase(str(value), str(pattern)):
            return False
    return True


def endpoint_key(e):
    return " ".join(f"{k}={e[k]}" for k in sorted(e))


def endpoint(limit, env):
    """Which endpoint of a limit an environment names: "" for a limit without endpoints; None when the limit has endpoints
    and the environment names none of their variables (one is then chosen)."""
    eps = limit.get("endpoints") or []
    if not eps:
        return ""
    named = {k: str(env[k]) for k in sorted({k for e in eps for k in e}) if k in env}
    return endpoint_key(named) if named else None


def used(limits, placed):
    """Sessions under way by limit and endpoint: {limit: {endpoint: sessions}}. placed: [{"spec", "sessions", "env"}], the
    parts that hold sessions now, each with the environment its worker was given. Counted anew from the parts every time:
    there is no counter that could drift, and a limit changed in the nodes file holds for what is already under way."""
    out = {x["name"]: {} for x in limits}
    for p in placed:
        for x in limits:
            if matches(x, p["spec"]):
                ep = endpoint(x, p.get("env") or {}) or ""
                out[x["name"]][ep] = out[x["name"]].get(ep, 0) + int(p.get("sessions") or 0)
    return out


def sessions(part, capacity, cap=None):
    """Sessions at a time of a part on a node with that many session cores. cap: the smallest limit the run is under.
    A part that asks for more than the largest node has (and was not split: there is one node, or it is a part already)
    takes what the largest has, as `dfb run -n` does on a machine with fewer cores."""
    spec = part["spec"]
    k = min(int(spec.get("n_concurrent") or min(part["targets"], capacity)), part["targets"], part.get("largest") or part["targets"])
    return max(1, min(k, cap) if cap else k)


def start_gap(spec, mine):
    """The seconds between two session starts that the worker of a run is given: the run's own where it names them, else
    the largest of the limits it is under (mine); None: neither says, and the worker takes its own default."""
    gaps = [x["start_gap"] for x in mine if x.get("start_gap") is not None]
    return spec["start_gap"] if spec.get("start_gap") is not None else (max(gaps) if gaps else None)


def under(mine, env, k, use, clocks, now, keep=False):
    """Does a part with k sessions at a time fit under every limit of its run now?
    -> (the variables of the endpoints chosen for it, [[limit, endpoint]], "") or (None, None, why not).
    keep: the part goes back to the node that holds what an earlier start of it made, and no endpoint is chosen for it
    now. The one it has is in `env`. Where it has none (the limit had no endpoints when its files were made), it goes
    on at none and is counted so, apart from the endpoints: given one now, it was refused by its own worker (another
    endpoint than the run was begun at) at every start, and failed."""
    chosen, tags = {}, []
    for x in mine:
        name, most = x["name"], x["max_sessions"]
        ep = endpoint(x, dict(env, **chosen))
        if ep is None and keep:
            ep = ""
        if ep is None:
            room = [(use[name].get(endpoint_key(e), 0), i) for i, e in enumerate(x["endpoints"])
                    if use[name].get(endpoint_key(e), 0) + k <= most and clocks.get(name, {}).get(endpoint_key(e), 0) <= now]
            if not room:
                return None, None, (f"limit {name}: none of its endpoints takes {k} more sessions now ("
                                    + ", ".join(f"{endpoint_key(e)}: {use[name].get(endpoint_key(e), 0)} of {most}" for e in x["endpoints"]) + ")")
            e = x["endpoints"][min(room)[1]]                             # the least used; among equals the first in the file
            chosen.update(e)
            ep = endpoint_key(e)
        else:
            at = f" at {ep}" if ep else ""
            if use[name].get(ep, 0) + k > most:
                return None, None, f"limit {name}{at}: {use[name].get(ep, 0)} of {most} sessions are under way, the run takes {k} at a time"
            wait = clocks.get(name, {}).get(ep, 0) - now
            if wait > 0:
                return None, None, f"limit {name}{at}: the sessions of the run started before it are still starting ({wait:.0f} s more)"
        tags.append([name, ep])
    return chosen, tags, ""


def settings(part, node):
    """The settings of a part's worker on a node, before an endpoint is chosen for it there. On the node that holds what an
    earlier start of it made (`prefer`): what that start gave it (`env`), the endpoint its files there were made at, or
    none. On any other node it starts from nothing, and what its job file names holds again. (The scheduler puts the
    endpoint of the files on a node in the place of the job file's where the two differ: Scheduler.made_at. Kept on
    another node, a run found made at one endpoint began from nothing at that one, or, made at none, at the least used.)
    A part may have files on more nodes than the one of its last start: it began again from nothing on a second node,
    and comes back to the first. `made` says for every node the scheduler started it on, or found it on, what its files
    there were made with, and that holds before all else. With the one `env` for every node, a run that came back to
    its first node was given there what it had been given for the second, and its worker refused it (another endpoint
    than its files were made at) at every start."""
    there = (part.get("made") or {}).get(node)
    if there is not None:
        return dict(there)
    own = dict(part["env"] if part.get("env") is not None else (part["spec"].get("env") or {}))
    return own if node == part.get("prefer") else dict(own, **(part["spec"].get("env") or {}))


def one(part, nodes, free, limits, use, clocks, now):
    """Where one part goes now. -> (decision, "") or (None, why it waits)."""
    spec = part["spec"]
    mine = [x for x in limits if matches(x, spec)]
    cap = min((x["max_sessions"] for x in mine), default=None)
    key, able, reasons = kind_key(kind(spec)), [], []
    # The node that holds what an earlier start of the part made: it continues there, and waits for room there. Sent to
    # any node with room, a run that was put back while its node was busy began from nothing elsewhere, and the targets
    # it had scored were folded a second time.
    held = part.get("prefer") if part.get("holds", True) and part.get("prefer") not in (part.get("avoid") or ()) else None
    if held:
        there = [n for n in nodes if n["name"] == held]
        if not there:
            return None, (f"it waits for {held}, which holds what an earlier start of it made: {held} takes no run now (it gives no answer, or a start failed there). "
                          f"`ready = false` for {held} in the nodes file lets it start from nothing on another node")
        if there[0]["can"].get(key):                                     # that node lacks what the run needs: no use waiting for it
            held = None
        else:
            nodes = there
    for n in nodes:
        lacks = n["can"].get(key)
        k = sessions(part, n["capacity"], cap)
        if held:
            # Back on the node that holds what it made it takes what that node has, as it did there before. Counted by the
            # largest node there is, a run that asked for more than its node has waited for ever, for an empty node,
            # once a larger node had joined the fleet.
            k = min(k, n["capacity"])
        if n["name"] in (part.get("avoid") or ()):
            reasons.append(f"{n['name']}: a start of it failed there")
        elif isolation(spec) == CONTAINER and n.get("no_container"):     # known from the nodes file, without asking the node
            reasons.append(f"{n['name']} lacks {n['no_container']}")
        elif lacks is None:
            reasons.append(f"{n['name']}: not asked yet whether it has what the run needs")
        elif lacks:
            reasons.append(f"{n['name']} lacks {lacks[0]}" + (f" (and {len(lacks) - 1} more)" if len(lacks) > 1 else ""))
        elif n.get("free_gb") is not None and n["free_gb"] < n["min_free_gb"]:
            reasons.append(f"{n['name']}: {n['free_gb']:g} GB free where runs go, {n['min_free_gb']:g} asked for")
        elif free[n["name"]] < k:
            reasons.append(f"{n['name']}: {free[n['name']]} of {n['capacity']} session cores free, the run takes {k} at a time")
        else:
            able.append((n, k))
    if not able:
        return None, (f"it waits for {held}, which holds what an earlier start of it made: " if held else "") + ("; ".join(reasons) or "no node takes runs now")
    # The node of an earlier start first (one that is not waited for: no session of the part was made there), then a node
    # that holds files of it from a start before that (`made`: it continues them there). Then most sessions at a time.
    # Then a run that needs no container goes where none can be made: placed by room alone, it took the one node that
    # could make containers while a run that needed them waited.
    plain, made = isolation(spec) != CONTAINER, part.get("made") or {}
    able.sort(key=lambda nk: (nk[0]["name"] != part.get("prefer"), nk[0]["name"] not in made, -nk[1], not (plain and closed(nk[0])), free[nk[0]["name"]] - nk[1],
                              -(nk[0].get("free_gb") or 0), nk[0]["name"]))
    why = ""
    for n, k in able:
        env, tags, why = under(mine, settings(part, n["name"]), k, use, clocks, now, keep=n["name"] == part.get("prefer") or n["name"] in made)
        if env is not None:
            return dict(part=part["name"], node=n["name"], sessions=k, env=env, limits=tags, start_gap=start_gap(spec, mine)), ""
    return None, why


def place(queue, nodes, limits, placed, clocks=None, now=0.0):
    """Place what can be placed now. queue: the parts that wait, in the order they are tried. nodes: the nodes that answered
    and take runs. placed: the parts that hold sessions now (see used). clocks: {limit: {endpoint: the time before which no
    further run starts there}}. -> ([decision], {part: why it waits}); decision = {"part", "node", "sessions", "env": the
    variables of the endpoints chosen for it, "limits": [[limit, endpoint]], "start_gap", "clocks": what to note}.
    A part that does not fit now does not hold back the ones behind it: a small run fills a gap a large one cannot use."""
    use = used(limits, placed)
    free = {n["name"]: n["free"] for n in nodes}
    clocks = {k: dict(v) for k, v in (clocks or {}).items()}
    out, waits = [], {}
    for part in queue:
        d, why = one(part, nodes, free, limits, use, clocks, now)
        if d is None:
            waits[part["name"]] = why
            continue
        free[d["node"]] -= d["sessions"]
        d["clocks"] = []
        for name, ep in d["limits"]:
            use[name][ep] = use[name].get(ep, 0) + d["sessions"]
            gap = next(x for x in limits if x["name"] == name).get("start_gap")
            if gap:
                # Until the starts of this part's sessions are over: counted with the gap its worker is given (the run's own, or
                # the largest of its limits'), where that is the longer. With the limit's own gap, the next run under a limit
                # of 6 seconds started after 120 while a worker that had been given 30 was still starting its twenty sessions.
                clocks.setdefault(name, {})[ep] = now + d["sessions"] * max(gap, d["start_gap"] or 0)
                d["clocks"].append([name, ep, clocks[name][ep]])
        out.append(d)
    return out, waits


def split_into(run, capacities, limits=()):
    """Into how many parts a run is split (0: it stays whole). run = {"spec", "targets", "split"}; capacities: the session
    cores of the nodes that could take it."""
    spec = run["spec"]
    if spec.get("shard") or run["targets"] < 2 or len(capacities) < 2:
        return 0
    wish = spec.get("n_concurrent") or (run["targets"] if run.get("split") else None)
    if not wish:
        return 0
    cap = min((x["max_sessions"] for x in limits if matches(x, spec)), default=None)
    wish = min(int(wish), run["targets"], cap or int(wish))
    cs = sorted(capacities, reverse=True)
    if cs[0] >= wish:
        return 0
    for n in range(2, min(len(cs), run["targets"]) + 1):
        if cs[n - 1] >= math.ceil(wish / n):
            return n
    return min(len(cs), run["targets"])                                  # all nodes together are too small: a part for each, and each takes what its node has


def part_specs(spec, n, targets):
    """The descriptions of the n parts of a run of that many targets. A run that asked for N sessions at a time asks for
    N / n in each part; one that named no number leaves it to the node of each part."""
    out = []
    for i in range(1, n + 1):
        mine = len([j for j in range(targets) if j % n == i - 1])          # how run.plan() cuts: every n-th target
        k = min(mine, math.ceil(spec["n_concurrent"] / n)) if spec.get("n_concurrent") else None
        out.append(dict(spec, name=f"{spec['name']}_part{i}of{n}", shard=[i, n], n_concurrent=k))
    return out
