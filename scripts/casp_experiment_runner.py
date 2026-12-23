#!/usr/bin/env python3
"""Run native AIOS sample agents against a local deterministic mock provider."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid


AIOS_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = AIOS_ROOT / "artifacts" / "casp"
AGENTS = {
    "example/assistant_agent": {
        "name": "assistant_agent",
        "version": "0.0.1",
        "task": "Compute 19 × 23 and reply with only the integer.",
    },
    "example/language_tutor": {
        "name": "language_tutor",
        "version": "0.0.2",
        "task": "Teach a beginner the English translation of Spanish “buenos días”.",
    },
}


def request_json(url: str, *, method: str = "GET", payload: dict | None = None, timeout: float = 5):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def ensure_local_agent_cache() -> None:
    """Fail closed on cache misses; never reach AgentHub from the mock runner."""
    try:
        from cerebrum.manager.agent import AgentManager
    except ImportError as exc:
        raise RuntimeError("Run this script with the pinned AIOS Python environment.") from exc

    manager = AgentManager("https://app.aios.foundation")
    missing = []
    for agent_id, details in AGENTS.items():
        author, name = agent_id.split("/", 1)
        cache_path = manager._get_cache_path(author, name, details["version"])
        if not cache_path.is_file():
            missing.append(str(cache_path))
    if missing:
        joined = "\n".join(f"  - {path}" for path in missing)
        raise RuntimeError(
            "Pinned Cerebrum agent packages are absent from the local cache. "
            "Seed the local Cerebrum cache from the pinned source checkout; "
            "the mock runner does not call AgentHub. Missing:\n" + joined
        )


def write_mock_config(path: Path, trace_path: Path, run_id: str, port: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "api_keys": {"groq": "", "gemini": ""},
        "llms": {
            "models": [{"name": "casp-deterministic-v1", "backend": "mock"}],
            "router": {"strategy": "sequential"},
            "log_mode": "console",
            "use_context_manager": False,
        },
        "memory": {
            "log_mode": "console",
            "provider": "in-house",
            "auto_extract": False,
            "auto_inject": False,
        },
        "storage": {
            "root_dir": f"/tmp/aios-casp-mock-storage-{run_id}",
            "use_vector_db": False,
        },
        "tool": {"mcp_server_script_path": "aios/tool/mcp_server.py"},
        "scheduler": {"log_mode": "console"},
        "agent_factory": {"log_mode": "console", "max_workers": 4},
        "server": {"host": "127.0.0.1", "port": port},
        "casp_instrumentation": {
            "enabled": True,
            "trace_path": str(trace_path),
            "run_id": run_id,
        },
    }
    import yaml

    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    path.chmod(0o600)


def start_kernel(config_path: Path, scenario: str, run_id: str, port: int) -> subprocess.Popen:
    env = os.environ.copy()
    # The mock mode must not inherit credentials or load a real provider key
    # from .env. The only completion target in this process is the mock patch.
    for name in (
        "OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY",
        "NOVITA_API_KEY", "HF_AUTH_TOKEN", "HF_TOKEN",
    ):
        env[name] = ""
    env.update(
        {
            "AIOS_CONFIG_PATH": str(config_path),
            "CASP_MOCK_PROVIDER": "1",
            "CASP_MOCK_SCENARIO": scenario,
            "CASP_RUN_ID": run_id,
            "CEREBRUM_KERNEL_URL": f"http://127.0.0.1:{port}",
            "PYTHONUNBUFFERED": "1",
        }
    )
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import uvicorn; from runtime.launch import app; "
            f"uvicorn.run(app, host='127.0.0.1', port={port}, log_level='warning')",
        ],
        cwd=AIOS_ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def wait_for_kernel(process: subprocess.Popen, base_url: str, timeout_s: float = 30) -> None:
    deadline = time.monotonic() + timeout_s
    last_error = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"AIOS kernel exited before becoming healthy (code {process.returncode}).")
        try:
            status = request_json(f"{base_url}/status", timeout=1)
            if status.get("status") == "ok":
                return
            last_error = status
        except Exception as exc:
            last_error = type(exc).__name__
        time.sleep(0.1)
    raise TimeoutError(f"AIOS kernel health check timed out: {last_error}")


def submit_agent(base_url: str, agent_id: str) -> tuple[int, str]:
    details = AGENTS[agent_id]
    payload = {
        "agent_id": agent_id,
        "agent_config": {"task": details["task"]},
    }
    response = request_json(
        f"{base_url}/agents/submit", method="POST", payload=payload, timeout=10
    )
    return int(response["execution_id"]), datetime.now(timezone.utc).isoformat()


def await_agent(base_url: str, execution_id: int, timeout_s: float = 90) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        result = request_json(f"{base_url}/agents/{execution_id}/status", timeout=10)
        if result.get("status") != "running":
            return result
        time.sleep(0.05)
    raise TimeoutError(f"Agent execution {execution_id} did not finish in {timeout_s:g}s")


def run_groups(base_url: str, mode: str) -> list[dict]:
    groups = []
    if mode in {"individual", "all"}:
        groups.extend(
            [
                ("assistant_individual", ["example/assistant_agent"]),
                ("language_tutor_individual", ["example/language_tutor"]),
            ]
        )
    if mode in {"concurrent", "all"}:
        groups.append(
            (
                "assistant_and_language_tutor_concurrent",
                ["example/assistant_agent", "example/language_tutor"],
            )
        )

    completed = []
    for group_name, agent_ids in groups:
        submitted = []
        for agent_id in agent_ids:
            execution_id, submit_time = submit_agent(base_url, agent_id)
            submitted.append(
                {"agent_id": agent_id, "execution_id": execution_id, "submit_time_utc": submit_time}
            )
        for item in submitted:
            item["result"] = await_agent(base_url, item["execution_id"])
        completed.append({"group": group_name, "submissions": submitted})
    return completed


def stop_kernel(process: subprocess.Popen, base_url: str) -> None:
    if process.poll() is not None:
        return
    try:
        request_json(f"{base_url}/core/cleanup", method="POST", payload={}, timeout=10)
    except Exception:
        pass
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)


def run_scenario(scenario: str, mode: str, port: int, overwrite: bool) -> tuple[Path, Path, dict]:
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    suffix = "success" if scenario == "success" else "provider-error"
    trace_path = ARTIFACT_ROOT / f"mock-{suffix}.jsonl"
    summary_path = ARTIFACT_ROOT / f"mock-{suffix}-summary.json"
    config_path = ARTIFACT_ROOT / f"mock-{suffix}-config.yaml"
    existing = [path for path in (trace_path, summary_path, config_path) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Preserving existing project artifacts. Pass --overwrite to replace: "
            + ", ".join(str(path) for path in existing)
        )
    for path in existing:
        path.unlink()

    run_id = f"mock-{suffix}-{uuid.uuid4()}"
    write_mock_config(config_path, trace_path, run_id, port)
    probe = socket.socket()
    try:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use; choose --port.")
    finally:
        probe.close()

    process = start_kernel(config_path, scenario, run_id, port)
    base_url = f"http://127.0.0.1:{port}"
    try:
        wait_for_kernel(process, base_url)
        results = run_groups(base_url, mode)
    finally:
        stop_kernel(process, base_url)

    records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    if not records:
        raise RuntimeError("AIOS agent submissions completed without writing any CASP traces.")
    execution_ids = {
        item["execution_id"]
        for group in results
        for item in group["submissions"]
    }
    traced_execution_ids = {record["agent_execution_id"] for record in records}
    if not execution_ids <= traced_execution_ids:
        missing = sorted(execution_ids - traced_execution_ids)
        raise RuntimeError(f"Some agent executions have no correlated syscall trace: {missing}")

    summary = {
        "run_id": run_id,
        "scenario": scenario,
        "mode": mode,
        "provider": "mock",
        "model": "mock/casp-deterministic-v1",
        "observation_mode": "deterministic_mock",
        "inference_requests_sent": 0,
        "trace_path": str(trace_path),
        "trace_record_count": len(records),
        "agent_groups": results,
        "trace_status_counts": {
            status: sum(record["execution_status"] == status for record in records)
            for status in sorted({record["execution_status"] for record in records})
        },
        "trace_metrics": {
            field: {
                "count": len(values),
                "min_ms": min(values) if values else None,
                "max_ms": max(values) if values else None,
                "mean_ms": round(sum(values) / len(values), 6) if values else None,
            }
            for field in (
                "queue_wait_duration_ms",
                "execution_duration_ms",
                "provider_duration_ms",
            )
            for values in [[
                record[field]
                for record in records
                if isinstance(record.get(field), (int, float))
            ]]
        },
        "token_usage": {
            "observed_trace_count": sum(record.get("total_tokens") is not None for record in records),
            "input_tokens_total": sum(record.get("input_tokens") or 0 for record in records),
            "output_tokens_total": sum(record.get("output_tokens") or 0 for record in records),
            "token_usage_source": "mock_provider; synthetic estimates, not empirical provider usage",
        },
        "sanitized_errors": sorted({
            record["error"] for record in records if record.get("error")
        }),
        "limits": {"max_output_tokens": 1000, "provider_timeout_s": 60, "provider_retries": 0},
        "limits_scope": "documented experiment caps; the mock boundary performs no external inference request",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return trace_path, summary_path, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("success", "provider_error", "all"), default="all")
    parser.add_argument("--mode", choices=("individual", "concurrent", "all"), default="all")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ensure_local_agent_cache()
    scenarios = ("success", "provider_error") if args.scenario == "all" else (args.scenario,)
    for index, scenario in enumerate(scenarios):
        port = args.port + index
        trace_path, summary_path, summary = run_scenario(
            scenario, args.mode, port, args.overwrite
        )
        print(
            json.dumps(
                {
                    "scenario": scenario,
                    "trace_path": str(trace_path),
                    "summary_path": str(summary_path),
                    "trace_record_count": summary["trace_record_count"],
                    "trace_status_counts": summary["trace_status_counts"],
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
