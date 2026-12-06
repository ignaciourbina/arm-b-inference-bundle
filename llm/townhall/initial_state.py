"""Initial-state store for the town-hall experiment (Sprint 24).

A seed's only job is the starting state of a run: which six Polis-grounded
agents sit in the room, with which weights, salience priors and parameters.
This module builds that state once, for seeds 1-200 in each of the three
rooms, and writes it to a fixed JSON store (`llm/townhall/initial_states/`,
one file per room). Every town-hall run, LLM or rule-based, then reads its
start from the store instead of drawing it, so all arms start from the same
state for a given (room, seed) by construction.

The store is built with today's population code (`build_empirical_agents`,
`np.random.default_rng(seed)`), so it reproduces exactly the starting states
of the archived A4, B1 and B3 runs.

After setup the LLM arm draws no random numbers (`llm/engine.py`,
`NoRandom`). The rule arm keeps its per-round draws, `default_rng(seed + r)`.

Commands::

    python -m llm.townhall.initial_state generate   # write the store
    python -m llm.townhall.initial_state check      # store vs the population code
    python -m llm.townhall.initial_state compare DIR [DIR ...]
        # store vs the starting state recorded in archived final traces
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import numbers
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from agora.agents import Agent, AgentParams  # type: ignore[import-untyped]
from agora.considerations import ArgumentPool  # type: ignore[import-untyped]

from llm.townhall.compositions import resolve_composition
from llm.townhall.data_loader import build_empirical_agents

SCHEMA = "sod-initial-state/1"
REPO_ROOT = Path(__file__).resolve().parents[2]
STORE_DIR = Path(__file__).resolve().parent / "initial_states"
STORE_ROOMS = ("polarized_n6", "symmetric_n6", "three_clusters_n6")
STORE_SEEDS = range(1, 201)
STORE_N_AGENTS = 6

DEFAULT_SCENARIO = REPO_ROOT / "llm/scenarios/minimum_wage_seattle_crossover.json"
DEFAULT_PROFILES = REPO_ROOT / "polis-analysis/output/ising_profiles.json"
DEFAULT_THETA = REPO_ROOT / "polis-analysis/output/irt_ising_theta.json"

# Source files whose content decides the stored state. Their sha256 goes into
# each store file, so a later change to any of them is visible.
GENERATOR_SOURCES = (
    "llm/townhall/initial_state.py",
    "llm/townhall/data_loader.py",
    "llm/townhall/compositions.py",
    "agora/src/agora/agents.py",
)

INITIAL_STATE_MODES = ("auto", "store", "build")


class InitialStateError(RuntimeError):
    """A run asked for a starting state the store cannot give it."""


# --------------------------------------------------------------------------
# hashing helpers


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def entry_sha256(entry: dict) -> str:
    return hashlib.sha256(canonical_json(entry).encode()).hexdigest()


# --------------------------------------------------------------------------
# serialisation of one starting state


def snapshot(agents: list[Agent], pool: ArgumentPool) -> list[dict]:
    """Round-0 snapshot, written exactly as both runners write theirs."""
    return [
        {
            "id": a.id,
            "opinion": round(a.opinion(pool), 4),
            "weights": {c: round(w, 4) for c, w in a.weights.items()},
        }
        for a in agents
    ]


def _plain(value: Any) -> Any:
    """numpy scalars -> Python floats/ints; JSON keeps float64 exactly."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    return value


def agent_to_dict(agent: Agent) -> dict:
    return {
        "id": agent.id,
        "params": {k: _plain(v) for k, v in dataclasses.asdict(agent.params).items()},
        "weights": {c: float(w) for c, w in agent.weights.items()},
        "latent_theta": _plain(agent.latent_theta),
        "salience_prior": ({c: float(w) for c, w in agent.salience_prior.items()}
                           if agent.salience_prior is not None else None),
    }


def agent_from_dict(d: dict) -> Agent:
    """Rebuild an agent the way `build_empirical_agents` constructs it."""
    return Agent(
        id=d["id"],
        params=AgentParams(**d["params"]),
        weights=dict(d["weights"]),
        latent_theta=d["latent_theta"],
        salience_prior=(dict(d["salience_prior"]) if d["salience_prior"] is not None else None),
    )


def build_entry(pool: ArgumentPool, room: str, seed: int,
                profiles_path: Path = DEFAULT_PROFILES,
                theta_path: Path = DEFAULT_THETA) -> dict:
    agents, profiles = build_empirical_agents(
        pool,
        n=STORE_N_AGENTS,
        seed=seed,
        profiles_path=profiles_path,
        theta_path=theta_path,
        composition=resolve_composition(room, n_agents=STORE_N_AGENTS),
    )
    return {
        "seed": seed,
        "agents": [agent_to_dict(a) for a in agents],
        "profiles": json.loads(json.dumps(profiles, default=_plain)),
        "round0_snapshot": snapshot(agents, pool),
    }


def agents_from_entry(entry: dict) -> tuple[list[Agent], list[dict]]:
    agents = [agent_from_dict(d) for d in entry["agents"]]
    profiles = json.loads(json.dumps(entry["profiles"]))
    return agents, profiles


# --------------------------------------------------------------------------
# the store


def store_path(room: str, store_dir: Path | None = None) -> Path:
    return (store_dir or STORE_DIR) / f"{room}.json"


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), *args],
                             capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def generate_store(store_dir: Path | None = None,
                   scenario_path: Path = DEFAULT_SCENARIO,
                   profiles_path: Path = DEFAULT_PROFILES,
                   theta_path: Path = DEFAULT_THETA) -> list[Path]:
    from llm.scenario_loader import load_scenario

    out_dir = store_dir or STORE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = load_scenario(scenario_path)
    written = []
    for room in STORE_ROOMS:
        comp = resolve_composition(room, n_agents=STORE_N_AGENTS)
        entries = {}
        for seed in STORE_SEEDS:
            entry = build_entry(pool, room, seed, profiles_path, theta_path)
            entries[str(seed)] = {**entry, "entry_sha256": entry_sha256(entry)}
        doc = {
            "schema": SCHEMA,
            "room": room,
            "n_agents": STORE_N_AGENTS,
            "composition": [[p, c, n] for (p, c), n in comp.items()],
            "seeds": [STORE_SEEDS.start, STORE_SEEDS.stop - 1],
            "inputs": {
                "scenario": {"file": scenario_path.name, "sha256": sha256_file(scenario_path)},
                "profiles": {"file": profiles_path.name, "sha256": sha256_file(profiles_path)},
                "theta": {"file": theta_path.name, "sha256": sha256_file(theta_path)},
            },
            "generator": {
                "command": "python -m llm.townhall.initial_state generate",
                "code_commit": _git("rev-parse", "HEAD"),
                "sources_sha256": {rel: sha256_file(REPO_ROOT / rel) for rel in GENERATOR_SOURCES},
                "population_rng": "numpy default_rng(seed) via build_empirical_agents",
            },
            "entries": entries,
        }
        path = store_path(room, out_dir)
        path.write_text(json.dumps(doc, indent=1) + "\n")
        written.append(path)
    return written


@lru_cache(maxsize=8)
def _load_store_cached(path_str: str) -> dict:
    doc = json.loads(Path(path_str).read_text())
    if doc.get("schema") != SCHEMA:
        raise InitialStateError(f"{path_str}: schema {doc.get('schema')!r} != {SCHEMA!r}")
    return doc


def load_store(room: str, store_dir: Path | None = None) -> dict:
    path = store_path(room, store_dir)
    if not path.exists():
        raise InitialStateError(f"no initial-state store for room {room!r} at {path}")
    return _load_store_cached(str(path))


def load_entry(room: str, seed: int, store_dir: Path | None = None) -> tuple[dict, dict]:
    """Return (store document, entry). Verifies the entry's hash."""
    doc = load_store(room, store_dir)
    entry = doc["entries"].get(str(seed))
    if entry is None:
        lo, hi = doc["seeds"]
        raise InitialStateError(
            f"seed {seed} is not in the initial-state store for {room} (seeds {lo}-{hi}). "
            f"Pass initial_state='build' to draw the start at run time instead."
        )
    body = {k: v for k, v in entry.items() if k != "entry_sha256"}
    if entry_sha256(body) != entry.get("entry_sha256"):
        raise InitialStateError(f"store entry {room}/seed {seed} does not match its recorded hash")
    return doc, body


def _check_input(doc: dict, key: str, path: Path | None) -> None:
    if path is None:
        return
    want = doc["inputs"][key]["sha256"]
    got = sha256_file(Path(path))
    if got != want:
        raise InitialStateError(
            f"{key} file {Path(path).name} (sha256 {got[:12]}) differs from the one the "
            f"store was built from ({doc['inputs'][key]['file']}, {want[:12]})"
        )


def initial_state_for_run(
    pool: ArgumentPool,
    *,
    room: str | None,
    seed: int,
    n_agents: int,
    mode: str = "auto",
    scenario_path: Path | None = None,
    profiles_path: Path | None = None,
    theta_path: Path | None = None,
    store_dir: Path | None = None,
) -> tuple[list[Agent], list[dict], dict]:
    """Starting agents and profiles for one run, plus the config stamp.

    mode "store": read the store; any mismatch is an error.
    mode "build": draw the start at run time with `build_empirical_agents`.
    mode "auto":  "store" for the paper's design (6 agents, one of the three
                  rooms), "build" for anything else. A seed outside the store
                  is an error, not a silent fallback.
    """
    if mode not in INITIAL_STATE_MODES:
        raise ValueError(f"initial_state must be one of {INITIAL_STATE_MODES}, got {mode!r}")
    in_design = room in STORE_ROOMS and n_agents == STORE_N_AGENTS
    use_store = mode == "store" or (mode == "auto" and in_design)
    if not use_store:
        agents, profiles = build_empirical_agents(
            pool, n=n_agents, seed=seed, profiles_path=profiles_path,
            theta_path=theta_path,
            composition=resolve_composition(room, n_agents=n_agents),
        )
        return agents, profiles, {"source": "build", "seed": seed}

    if not in_design:
        raise InitialStateError(
            f"the store covers {STORE_N_AGENTS} agents in {STORE_ROOMS}; "
            f"got n_agents={n_agents}, room={room!r}"
        )
    assert room is not None
    if scenario_path is None:
        raise InitialStateError("store mode needs the scenario file the store was built from")
    doc, entry = load_entry(room, seed, store_dir)
    _check_input(doc, "scenario", scenario_path)
    _check_input(doc, "profiles", profiles_path)
    _check_input(doc, "theta", theta_path)
    agents, profiles = agents_from_entry(entry)
    if snapshot(agents, pool) != entry["round0_snapshot"]:
        raise InitialStateError(f"store entry {room}/seed {seed}: round-0 state does not "
                                f"reproduce under this scenario")
    stamp = {
        "source": "store",
        "store_file": store_path(room, store_dir).name,
        "store_sha256": sha256_file(store_path(room, store_dir)),
        "entry_sha256": entry_sha256(entry),
        "seed": seed,
    }
    return agents, profiles, stamp


# --------------------------------------------------------------------------
# checks used by the validators


def check_record_against_store(rec: dict, store_dir: Path | None = None) -> list[str]:
    """Errors for a final trace whose starting state is not its store entry."""
    cfg = rec.get("config", {})
    stamp = cfg.get("initial_state")
    if not isinstance(stamp, dict) or stamp.get("source") != "store":
        return [f"config.initial_state={stamp!r}: the run did not start from the store"]
    room, seed = cfg.get("composition"), cfg.get("seed")
    try:
        _, entry = load_entry(room, seed, store_dir)
    except InitialStateError as e:
        return [str(e)]
    errors = []
    if stamp.get("entry_sha256") != entry_sha256(entry):
        errors.append("config.initial_state.entry_sha256 differs from the store entry")
    if stamp.get("store_sha256") != sha256_file(store_path(room, store_dir)):
        errors.append("config.initial_state.store_sha256 differs from the store file")
    if rec.get("profiles") != entry["profiles"]:
        errors.append("profiles differ from the store entry")
    snaps = rec.get("snapshots") or [None]
    if snaps[0] != entry["round0_snapshot"]:
        errors.append("round-0 snapshot differs from the store entry")
    return errors


_FINAL_RE = re.compile(r"_(polarized|symmetric|three_clusters)_n6_(?:t8_)?s(\d+)_\d+\.json$")


def compare_finals(dirs: list[Path], store_dir: Path | None = None) -> dict[str, int]:
    """Count archived finals whose recorded start equals / differs from the store."""
    counts = {"same": 0, "different": 0, "outside_store": 0}
    for d in dirs:
        for p in sorted(Path(d).glob("*.json")):
            if "_trace_" in p.name or p.name.endswith("_checkpoint.json"):
                continue
            m = _FINAL_RE.search(p.name)
            if not m:
                continue
            room, seed = f"{m.group(1)}_n6", int(m.group(2))
            if seed not in STORE_SEEDS:
                counts["outside_store"] += 1
                continue
            rec = json.loads(p.read_text())
            _, entry = load_entry(room, seed, store_dir)
            same = (rec.get("profiles") == entry["profiles"]
                    and (rec.get("snapshots") or [None])[0] == entry["round0_snapshot"])
            counts["same" if same else "different"] += 1
            if not same:
                print(f"  differs: {p}", file=sys.stderr)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate", help="write the store")
    sub.add_parser("check", help="rebuild every entry and compare with the store")
    cmp = sub.add_parser("compare", help="compare archived finals with the store")
    cmp.add_argument("dirs", nargs="+", type=Path)
    args = ap.parse_args()

    if args.cmd == "generate":
        for p in generate_store():
            print(f"wrote {p.relative_to(REPO_ROOT)}  sha256 {sha256_file(p)}")
    elif args.cmd == "check":
        from llm.scenario_loader import load_scenario
        pool = load_scenario(DEFAULT_SCENARIO)
        bad = 0
        for room in STORE_ROOMS:
            for seed in STORE_SEEDS:
                _, entry = load_entry(room, seed)
                if build_entry(pool, room, seed) != entry:
                    bad += 1
                    print(f"  differs: {room} seed {seed}")
        print(f"{len(STORE_ROOMS) * len(STORE_SEEDS) - bad} entries match, {bad} differ")
        sys.exit(1 if bad else 0)
    else:
        counts = compare_finals(args.dirs)
        print(counts)
        sys.exit(1 if counts["different"] else 0)


if __name__ == "__main__":
    main()
