"""Per-run provenance block for town-hall traces (Sprint 24).

Every final trace carries `config.provenance`: which weights, server, sampling
settings, hardware and code produced it, read at run time rather than typed
into a validator afterwards. No home or scratch path is recorded: paths are
reduced to file names.

The job launcher exports what only it knows (environment contract, shared
with `ops/seawulf/rerun/rerun_cell.sbatch`):

    LLM_WEIGHTS_SHA256    full sha256 of the GGUF being served (required for a
                          local server)
    LLM_SERVER_CMD        the llama-server command line (required for a local
                          server; paths are reduced to file names here anyway)
    LLM_REASONING         "on" or "off" (required for a local server)
    LLM_REASONING_BUDGET  the reasoning budget, when reasoning is on
    LLM_LLAMACPP_BUILD    llama.cpp commit and build tag
    LLM_GPU               count, model and driver of the serving GPU(s)
    LLM_WEIGHTS_SOURCE    repository and revision of the weights (optional)
    SOD_CODE_COMMIT       commit of a `git archive` export with no .git
    SOD_CODE_DIRTY        "0"/"1" for such an export

The runner reads the rest itself: the server's /props, the sampling settings
the client sends, the code commit and dirty flag (git), the GPU (nvidia-smi,
when LLM_GPU is unset), and the Python and package versions.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_LOCAL_ENV = ("LLM_WEIGHTS_SHA256", "LLM_SERVER_CMD", "LLM_REASONING")
CLOUD_FLAVORS = ("bedrock", "openai-cloud")
PACKAGES = ("numpy", "aiohttp", "scipy")

# Server /props fields that change while a server runs; kept out so that every
# run of one collection records the same server block.
_VOLATILE_PROPS = {"prompt", "next_token", "is_processing", "id", "id_task",
                   "n_decoded", "n_remaining", "tokens", "has_next_token"}

_ABS_PATH = re.compile(r"(?<![\w.:/])(?:~|/)[^\s'\"=,:;]*/([^\s/'\"=,:;]+)")
PRIVATE_PATH_MARKERS = ("/home/", "/gpfs/", "/scratch/", "/Users/", "/tmp/", "/media/")


class ProvenanceError(RuntimeError):
    """A run against a local server is missing provenance the launcher must give."""


class ResumeMismatchError(ValueError):
    """A checkpoint was written under another config, start or provenance.

    Resuming would mix two setups in one run, for example other weights or
    another server command. Restarting cannot fix it, so the run stops
    (Sprint 24). Hardware does not count: see `without_hardware`.
    """


# IU, 2026-12-06: differences in hardware (GPU model and count, driver) are
# recorded but are not a reason to refuse a resume or to split a collection.
HARDWARE_KEYS = ("hardware",)


def without_hardware(block: Any) -> Any:
    """The provenance block as compared between runs: hardware left out."""
    if not isinstance(block, dict):
        return block
    return {k: v for k, v in block.items() if k not in HARDWARE_KEYS}


def strip_paths(value: Any) -> Any:
    """Reduce every absolute path inside strings to its file name."""
    if isinstance(value, str):
        return _ABS_PATH.sub(lambda m: m.group(1), value)
    if isinstance(value, dict):
        return {k: strip_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [strip_paths(v) for v in value]
    return value


def private_paths(value: Any, where: str = "config") -> list[str]:
    """Locations of strings that still look like a home or scratch path."""
    found: list[str] = []
    if isinstance(value, str):
        if any(m in value for m in PRIVATE_PATH_MARKERS):
            found.append(where)
    elif isinstance(value, dict):
        for k, v in value.items():
            found += private_paths(v, f"{where}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            found += private_paths(v, f"{where}[{i}]")
    return found


def is_local(client: Any) -> bool:
    return getattr(client, "api_flavor", None) not in CLOUD_FLAVORS


def _env(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def _fetch_props(base_url: str) -> dict:
    with urllib.request.urlopen(f"{base_url}/props", timeout=5) as resp:
        return json.load(resp)


def server_block(client: Any) -> dict:
    """What the server reports about itself, without paths or volatile fields."""
    flavor = getattr(client, "api_flavor", None)
    if flavor == "bedrock":
        return {"backend": "bedrock", "region": getattr(client, "region", None)}
    if flavor == "openai-cloud":
        return {"backend": "openai-cloud"}
    try:
        props = _fetch_props(client.base_url)
    except (OSError, ValueError) as e:  # recorded; the validator fails the run on it
        return {"error": f"/props unavailable: {type(e).__name__}"}
    gen = props.get("default_generation_settings") or {}
    params = gen.get("params") if isinstance(gen.get("params"), dict) else {}
    template = props.get("chat_template")
    return strip_paths({
        "build_info": props.get("build_info"),
        "model_file": Path(props["model_path"]).name if props.get("model_path") else None,
        "total_slots": props.get("total_slots"),
        "n_ctx_slot": gen.get("n_ctx"),
        "chat_template_sha256": (hashlib.sha256(template.encode()).hexdigest()
                                 if isinstance(template, str) else None),
        "generation_defaults": {k: v for k, v in sorted(params.items())
                                if k not in _VOLATILE_PROPS},
        "modalities": props.get("modalities"),
    })


def sampling_block(client: Any) -> dict:
    """The sampling settings the client sends (llm/client.py)."""
    max_tokens = getattr(client, "max_tokens", None)
    return {
        "client": type(client).__name__,
        "api_flavor": getattr(client, "api_flavor", None),
        "model": getattr(client, "model", None),
        "temperature": getattr(client, "temperature", None),
        "max_tokens": max_tokens,
        "max_tokens_tool_calls": (max(max_tokens, 2048) if isinstance(max_tokens, int) else None),
        "tool_choice": _env("LLM_TOOL_CHOICE") or "auto",
        "first_attempt_seed": None,
        "retry": "fresh random seed and doubled max_tokens (llm/client.py)",
    }


def _nvidia_smi() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    return f"{len(out)}x " + "; ".join(sorted({line.strip() for line in out}))


def hardware_block() -> dict:
    gpu = _env("LLM_GPU")
    if gpu:
        return {"gpu": gpu, "source": "LLM_GPU"}
    smi = _nvidia_smi()
    return {"gpu": smi, "source": "nvidia-smi" if smi else None}


def code_block() -> dict:
    commit = _env("SOD_CODE_COMMIT")
    if commit:
        dirty_env = _env("SOD_CODE_DIRTY")
        return {"commit": commit, "dirty": dirty_env not in (None, "0", "false"),
                "source": "SOD_CODE_COMMIT"}
    try:
        head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10,
                              check=True).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no",
             "--", "llm", "agora/src", ":(glob)pipeline/*.py"],
            capture_output=True, text=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None, "source": None}
    return {"commit": head, "dirty": bool(status), "source": "git"}


def environment_block() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "packages": versions}


def collect(client: Any | None) -> dict:
    """The provenance block for one run. `client` is None for the rule arm."""
    block: dict[str, Any] = {"schema": "sod-provenance/1"}
    if client is not None:
        local = is_local(client)
        if local:
            missing = [name for name in REQUIRED_LOCAL_ENV if not _env(name)]
            if missing:
                raise ProvenanceError(
                    "refusing to start against a local server without provenance: "
                    f"set {', '.join(missing)} (see llm/provenance.py)"
                )
            sha = _env("LLM_WEIGHTS_SHA256") or ""
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ProvenanceError("LLM_WEIGHTS_SHA256 must be the full 64-character sha256")
        block["weights"] = {
            "sha256": _env("LLM_WEIGHTS_SHA256"),
            "source": _env("LLM_WEIGHTS_SOURCE"),
        }
        block["server"] = server_block(client)
        block["server_cmd"] = strip_paths(_env("LLM_SERVER_CMD"))
        block["llamacpp_build"] = _env("LLM_LLAMACPP_BUILD")
        block["reasoning"] = {"mode": _env("LLM_REASONING"),
                              "budget": _env("LLM_REASONING_BUDGET")}
        block["sampling"] = sampling_block(client)
        block["hardware"] = hardware_block()
    block["code"] = code_block()
    block["environment"] = environment_block()
    return strip_paths(block)


def missing_fields(block: Any, *, llm: bool) -> list[str]:
    """Fields a complete provenance block must have (used by the validators).

    Every run needs the code commit and the Python version. An LLM run also
    needs its sampling settings and the server block; a run against a local
    server also needs the weights hash, the server command line, the
    reasoning setting and the GPU.
    """
    if not isinstance(block, dict):
        return ["provenance"]
    need: list[tuple[str, str | None]] = [("code", "commit"), ("environment", "python")]
    local = False
    if llm:
        sampling = block.get("sampling") if isinstance(block.get("sampling"), dict) else {}
        local = sampling.get("api_flavor") not in CLOUD_FLAVORS
        need += [("sampling", "temperature")]
        if local:
            need += [("weights", "sha256"), ("server_cmd", None), ("reasoning", "mode"),
                     ("hardware", "gpu")]
    out = []
    for key, sub in need:
        val = block.get(key)
        if sub is not None:
            val = val.get(sub) if isinstance(val, dict) else None
        if val in (None, "", [], {}):
            out.append(f"provenance.{key}" + (f".{sub}" if sub else ""))
    if llm:
        server = block.get("server")
        if not isinstance(server, dict) or not server or server.get("error"):
            out.append("provenance.server")
    return out
