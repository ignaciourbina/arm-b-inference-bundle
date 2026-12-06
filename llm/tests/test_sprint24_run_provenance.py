"""Sprint 24 backport: initial-state store, no random draws in the LLM arm, provenance.

The store tests run against this commit's own population code, so they show
that the store reproduces the starting states this code builds."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from agora.agents import Agent  # type: ignore[import-untyped]

from llm import provenance
from llm.client import LLMClient
from llm.engine import (
    AgenticLLMEngine,
    EmptyRepertoireError,
    NoRandom,
    NoRandomDrawError,
)
from llm.scenario_loader import load_scenario
from llm.townhall import initial_state as ist
from llm.townhall.compositions import resolve_composition
from llm.townhall.data_loader import build_empirical_agents

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def pool():
    return load_scenario(ist.DEFAULT_SCENARIO)


# --------------------------------------------------------------------------
# the store


def test_store_covers_the_design():
    for room in ist.STORE_ROOMS:
        doc = ist.load_store(room)
        assert doc["schema"] == ist.SCHEMA
        assert doc["room"] == room and doc["n_agents"] == 6
        assert sorted(int(s) for s in doc["entries"]) == list(ist.STORE_SEEDS)
        assert doc["inputs"]["scenario"]["sha256"] == ist.sha256_file(ist.DEFAULT_SCENARIO)


@pytest.mark.parametrize("room", ist.STORE_ROOMS)
@pytest.mark.parametrize("seed", [1, 57, 200])
def test_store_entry_is_what_the_population_code_builds(pool, room, seed):
    _, entry = ist.load_entry(room, seed)
    assert ist.build_entry(pool, room, seed) == entry


@pytest.mark.parametrize("seed", [3, 131])
def test_agents_from_store_equal_agents_built_at_run_time(pool, seed):
    room = "polarized_n6"
    built, built_profiles = build_empirical_agents(
        pool, n=6, seed=seed, profiles_path=ist.DEFAULT_PROFILES,
        theta_path=ist.DEFAULT_THETA, composition=resolve_composition(room, n_agents=6))
    stored, stored_profiles = ist.agents_from_entry(ist.load_entry(room, seed)[1])
    for a, b in zip(built, stored):
        assert a.id == b.id and a.params == b.params
        assert list(a.weights.items()) == list(b.weights.items())  # order matters for draws
        assert a.latent_theta == b.latent_theta
        assert list(a.salience_prior.items()) == list(b.salience_prior.items())
    assert json.loads(json.dumps(built_profiles)) == stored_profiles


def test_store_snapshot_is_written_like_the_runner(pool):
    from llm.townhall import runner
    agents, _ = ist.agents_from_entry(ist.load_entry("symmetric_n6", 9)[1])
    assert ist.snapshot(agents, pool) == runner.snapshot_agents(agents, pool)


def test_auto_mode_refuses_a_seed_outside_the_store(pool):
    with pytest.raises(ist.InitialStateError, match="not in the initial-state store"):
        ist.initial_state_for_run(pool, room="polarized_n6", seed=201, n_agents=6,
                                  mode="auto", scenario_path=ist.DEFAULT_SCENARIO)


def test_build_mode_draws_outside_the_store(pool):
    agents, _, stamp = ist.initial_state_for_run(
        pool, room="polarized_n6", seed=401, n_agents=6, mode="build",
        profiles_path=ist.DEFAULT_PROFILES, theta_path=ist.DEFAULT_THETA)
    assert stamp == {"source": "build", "seed": 401} and len(agents) == 6


def test_store_mode_rejects_other_input_files(pool, tmp_path):
    other = tmp_path / "profiles.json"
    other.write_text("{}")
    with pytest.raises(ist.InitialStateError, match="differs from the one the store was built"):
        ist.initial_state_for_run(pool, room="polarized_n6", seed=1, n_agents=6, mode="store",
                                  scenario_path=ist.DEFAULT_SCENARIO, profiles_path=other)


def test_record_check_accepts_its_entry_and_catches_a_change(pool):
    _, _, stamp = ist.initial_state_for_run(pool, room="three_clusters_n6", seed=12,
                                            n_agents=6, scenario_path=ist.DEFAULT_SCENARIO)
    _, entry = ist.load_entry("three_clusters_n6", 12)
    rec = {"config": {"composition": "three_clusters_n6", "seed": 12, "initial_state": stamp},
           "profiles": entry["profiles"], "snapshots": [entry["round0_snapshot"]]}
    assert ist.check_record_against_store(rec) == []
    rec["snapshots"] = [json.loads(json.dumps(entry["round0_snapshot"]))]
    rec["snapshots"][0][0]["opinion"] += 0.0001
    assert "round-0 snapshot differs from the store entry" in ist.check_record_against_store(rec)
    rec["config"]["initial_state"] = {"source": "build", "seed": 12}
    assert ist.check_record_against_store(rec)[0].startswith("config.initial_state=")


# --------------------------------------------------------------------------
# no random draws in the LLM arm after setup


def test_no_random_fails_on_any_draw():
    rng = NoRandom()
    with pytest.raises(NoRandomDrawError):
        rng.choice([1, 2])
    with pytest.raises(NoRandomDrawError):
        rng.random()


def test_empty_repertoire_fails_instead_of_voicing_at_random(pool):
    engine = AgenticLLMEngine(client=LLMClient())
    agent = Agent(id="TH_00", params=ist.AgentParams())
    with pytest.raises(EmptyRepertoireError):
        engine.voice(agent, pool, NoRandom())


def test_llm_round_lets_the_empty_repertoire_error_through(pool):
    from llm.townhall.runner import run_round

    class _Engine:
        def voice(self, agent, pool, rng):
            raise EmptyRepertoireError("TH_00/voice: empty repertoire")

    agent = Agent(id="TH_00", params=ist.AgentParams(), weights={})
    with pytest.raises(EmptyRepertoireError):
        run_round(1, [agent], pool, _Engine(), NoRandom(), 0)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# provenance


def test_strip_paths_keeps_file_names_only():
    cmd = ("llama-server --model /gpfs/home/someone/.cache/llama-models/r0715/m-Q8_0.gguf "
           "--port 20434 --alias=~/.cache/x/alias.bin")
    out = provenance.strip_paths(cmd)
    assert out == "llama-server --model m-Q8_0.gguf --port 20434 --alias=alias.bin"
    assert provenance.strip_paths("http://127.0.0.1:20434/v1") == "http://127.0.0.1:20434/v1"
    assert provenance.private_paths({"a": [out]}) == []
    assert provenance.private_paths({"a": ["/home/x/y"]}) == ["config.a[0]"]


def test_local_run_without_launcher_provenance_refuses_to_start(monkeypatch):
    for name in provenance.REQUIRED_LOCAL_ENV:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(provenance.ProvenanceError, match="LLM_WEIGHTS_SHA256"):
        provenance.collect(LLMClient())


def test_short_weights_hash_is_refused(monkeypatch):
    monkeypatch.setenv("LLM_WEIGHTS_SHA256", "996d0877")
    monkeypatch.setenv("LLM_SERVER_CMD", "llama-server")
    monkeypatch.setenv("LLM_REASONING", "on")
    with pytest.raises(provenance.ProvenanceError, match="64-character"):
        provenance.collect(LLMClient())


def test_complete_block_for_a_local_run(monkeypatch):
    monkeypatch.setenv("LLM_WEIGHTS_SHA256", "996d0877" + "0" * 56)
    monkeypatch.setenv("LLM_SERVER_CMD",
                       "llama-server -m /gpfs/home/someone/models/gemma-4-E2B-it-Q8_0.gguf -np 12")
    monkeypatch.setenv("LLM_REASONING", "on")
    monkeypatch.setenv("LLM_REASONING_BUDGET", "256")
    monkeypatch.setenv("LLM_GPU", "2x NVIDIA A100 80GB PCIe; driver 550")
    monkeypatch.setenv("LLM_LLAMACPP_BUILD", "1844325/build-a100")
    props = {
        "model_path": "/gpfs/home/someone/models/gemma-4-E2B-it-Q8_0.gguf",
        "total_slots": 12,
        "build_info": "b1844325",
        "chat_template": "{{ messages }}",
        "default_generation_settings": {"n_ctx": 4096, "prompt": "volatile",
                                        "params": {"temperature": 0.8, "top_k": 40}},
    }
    monkeypatch.setattr(provenance, "_fetch_props", lambda url: props)
    block = provenance.collect(LLMClient(temperature=0.3, max_tokens=512))
    assert provenance.missing_fields(block, llm=True) == []
    assert provenance.private_paths(block) == []
    assert block["server"]["model_file"] == "gemma-4-E2B-it-Q8_0.gguf"
    assert "prompt" not in json.dumps(block["server"])
    assert block["sampling"]["temperature"] == 0.3
    assert block["server_cmd"].endswith("-m gemma-4-E2B-it-Q8_0.gguf -np 12")


def test_rule_arm_block_has_code_and_environment():
    block = provenance.collect(None)
    assert provenance.missing_fields(block, llm=False) == []
    assert "weights" not in block


def test_cloud_runs_need_no_weights_hash():
    block = {"code": {"commit": "x"}, "environment": {"python": "3"},
             "sampling": {"api_flavor": "openai-cloud", "temperature": 1.0},
             "server": {"backend": "openai-cloud"}}
    assert provenance.missing_fields(block, llm=True) == []


def test_runner_cli_prints_the_marker_and_exits_3_without_provenance(tmp_path):
    import os

    env = {k: v for k, v in os.environ.items() if k not in provenance.REQUIRED_LOCAL_ENV}
    env["PYTHONPATH"] = f"{REPO}:{REPO / 'agora/src'}"
    out = subprocess.run(
        [sys.executable, "-m", "llm.townhall.runner", "--agents", "6", "--rounds", "1",
         "--seed", "1", "--composition", "polarized_n6", "--empirical-init",
         "--scenario-path", str(ist.DEFAULT_SCENARIO),
         "--profiles-path", str(ist.DEFAULT_PROFILES), "--theta-path", str(ist.DEFAULT_THETA),
         "--output-dir", str(tmp_path)],
        capture_output=True, text=True, cwd=REPO, env=env, check=False)
    assert out.returncode == 3
    assert "[FATAL-DESIGN] ProvenanceError" in out.stdout


def _local_provenance_env(monkeypatch, gpu: str) -> None:
    monkeypatch.setenv("LLM_WEIGHTS_SHA256", "996d0877" + "0" * 56)
    monkeypatch.setenv("LLM_SERVER_CMD", "llama-server -np 12")
    monkeypatch.setenv("LLM_REASONING", "on")
    monkeypatch.setenv("LLM_GPU", gpu)
    monkeypatch.setattr(provenance, "_fetch_props",
                        lambda url: {"build_info": "b1844325", "total_slots": 12})


def test_resume_under_other_weights_stops_the_run(tmp_path, monkeypatch):
    from llm.townhall import runner
    from llm.townhall.history import TownHallRecord

    assert provenance.ResumeMismatchError in runner.DESIGN_ERRORS
    _local_provenance_env(monkeypatch, "2x NVIDIA A100, driver 550")
    tag = "s24_resume_s1"
    _, _, stamp = ist.initial_state_for_run(
        load_scenario(ist.DEFAULT_SCENARIO), room="polarized_n6", seed=1, n_agents=6,
        scenario_path=ist.DEFAULT_SCENARIO)
    earlier = provenance.collect(LLMClient(max_tokens=512, temperature=0.3))
    earlier["weights"]["sha256"] = "e049411c" + "0" * 56  # other weights
    TownHallRecord(config={"topic": "minimum_wage_seattle", "n_agents": 6, "n_rounds": 8,
                           "seed": 1, "initial_state": stamp, "provenance": earlier}
                   ).to_json(tmp_path / f"townhall_minimum_wage_seattle_{tag}_checkpoint.json")
    with pytest.raises(provenance.ResumeMismatchError, match="provenance"):
        runner.run_townhall(topic="minimum_wage_seattle", n_agents=6, n_rounds=8, seed=1,
                            output_dir=tmp_path, scenario_path=ist.DEFAULT_SCENARIO,
                            empirical_init=True, profiles_path=ist.DEFAULT_PROFILES,
                            theta_path=ist.DEFAULT_THETA, run_tag=tag,
                            composition="polarized_n6", resume=True)


def test_hardware_is_recorded_but_not_compared(monkeypatch):
    _local_provenance_env(monkeypatch, "2x NVIDIA A100, driver 550")
    a = provenance.collect(LLMClient(max_tokens=512, temperature=0.3))
    _local_provenance_env(monkeypatch, "2x NVIDIA V100, driver 535")
    b = provenance.collect(LLMClient(max_tokens=512, temperature=0.3))
    assert a["hardware"] != b["hardware"]
    assert provenance.without_hardware(a) == provenance.without_hardware(b)
