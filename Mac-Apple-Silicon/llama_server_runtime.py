"""Manage the bundled local llama-server sidecar for PaddleOCR-VL."""
from __future__ import annotations

import os
import subprocess
import time
import urllib.error
import urllib.request
import json
from pathlib import Path

MODEL_DIRNAME = "PaddleOCR-VL-1.6-GGUF"
MODEL_FILENAME = "model.gguf"
MMPROJ_FILENAME = "mmproj-model.gguf"
MODEL_ALIAS = "PaddleOCR-VL-1.6-GGUF"
DEFAULT_PORT = 8111


def executable_path(root: Path, platform: str) -> Path:
    root = Path(root)
    override = os.environ.get("PADDLEOCR_LLAMA_SERVER_BIN")
    if override:
        path = Path(override)
        return path if path.is_absolute() else root / path
    folder = root / "llama-server"
    names = ("llama-server",) if platform == "mac" else ("llama-server.exe", "llama-server")
    for name in names:
        direct = folder / name
        if direct.is_file():
            return direct
    for name in names:
        matches = sorted(folder.rglob(name)) if folder.is_dir() else []
        if matches:
            return matches[0]
    return folder / names[0]


def asset_paths(root: Path, platform: str) -> dict[str, Path]:
    root = Path(root)
    return {
        "llama-server executable": executable_path(root, platform),
        "GGUF VLM model": root / "models" / MODEL_DIRNAME / MODEL_FILENAME,
        "multimodal projector": root / "models" / MODEL_DIRNAME / MMPROJ_FILENAME,
    }


def asset_state(root: Path, platform: str) -> dict:
    paths = asset_paths(root, platform)
    missing = [label for label, path in paths.items() if not path.is_file()]
    binary = paths["llama-server executable"]
    if platform == "mac" and binary.is_file() and not os.access(binary, os.X_OK):
        missing.append("llama-server executable permission (+x)")
    return {
        "ready": not missing,
        "missing": missing,
        "paths": {label: str(path) for label, path in paths.items()},
    }


def _probe_model_id(base_url: str) -> str | None:
    url = base_url.rstrip("/") + "/models"
    with urllib.request.urlopen(url, timeout=2) as response:
        payload = json.loads(response.read().decode("utf-8"))
    entries = payload.get("data", []) if isinstance(payload, dict) else []
    if entries and isinstance(entries[0], dict):
        model_id = entries[0].get("id")
        return str(model_id) if model_id else None
    return None


def _tail(path: Path, limit: int = 3000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-limit:]
    except OSError:
        return "(server log is unavailable)"


def start_server(root: Path, outputs: Path, platform: str):
    """Start local llama-server and return (process, base_url, model_id, log_path)."""
    root, outputs = Path(root), Path(outputs)
    state = asset_state(root, platform)
    if not state["ready"]:
        raise RuntimeError(
            "llama-server engine is not ready. Missing: " + ", ".join(state["missing"])
        )
    paths = asset_paths(root, platform)
    binary = paths["llama-server executable"]
    model = paths["GGUF VLM model"]
    mmproj = paths["multimodal projector"]
    if platform == "mac" and not os.access(binary, os.X_OK):
        raise RuntimeError(f"{binary} is not executable. Run: chmod +x '{binary}'")

    port = int(os.environ.get("PADDLEOCR_LLAMA_SERVER_PORT", str(DEFAULT_PORT)))
    base_url = f"http://127.0.0.1:{port}/v1"
    alias = os.environ.get("PADDLEOCR_LLAMA_MODEL_NAME", MODEL_ALIAS)
    ngl = os.environ.get("PADDLEOCR_LLAMA_N_GPU_LAYERS", "99")
    temperature = os.environ.get("PADDLEOCR_LLAMA_TEMPERATURE", "0")
    log_path = outputs / "llama-server.log"
    outputs.mkdir(parents=True, exist_ok=True)

    # Refuse to kill or silently reuse an unrelated service on the fixed local port.
    try:
        _probe_model_id(base_url)
    except Exception:
        pass
    else:
        raise RuntimeError(
            f"Port {port} already has an OpenAI-compatible server. Stop it before selecting llama-server."
        )

    command = [
        str(binary), "-m", str(model), "--mmproj", str(mmproj),
        "--alias", alias, "--host", "127.0.0.1", "--port", str(port),
        "-ngl", ngl, "--temp", temperature,
    ]
    server_env = os.environ.copy()
    server_env["PATH"] = str(binary.parent) + os.pathsep + server_env.get("PATH", "")
    if platform == "mac":
        for key in ("DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"):
            current = server_env.get(key, "")
            server_env[key] = str(binary.parent) + (os.pathsep + current if current else "")

    popen_kwargs = {
        "cwd": str(binary.parent),
        "env": server_env,
        "stdout": None,
        "stderr": subprocess.STDOUT,
    }
    log_file = open(log_path, "ab", buffering=0)
    popen_kwargs["stdout"] = log_file
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    elif os.name != "nt":
        popen_kwargs["start_new_session"] = True
    print(f"[llama-server] Starting: {command[0]} -m {model.name} --mmproj {mmproj.name} on 127.0.0.1:{port}", flush=True)
    try:
        process = subprocess.Popen(command, **popen_kwargs)
    except Exception:
        log_file.close()
        raise
    finally:
        # Popen has duplicated the descriptor on supported platforms.
        try:
            log_file.close()
        except Exception:
            pass

    deadline = time.monotonic() + float(os.environ.get("PADDLEOCR_LLAMA_START_TIMEOUT", "300"))
    last_error = "waiting for /v1/models"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"llama-server exited during startup (code {process.returncode}). "
                f"Log: {log_path}\n{_tail(log_path)}"
            )
        try:
            model_id = _probe_model_id(base_url)
            if model_id:
                return process, base_url, model_id, log_path
            last_error = "/v1/models returned no model ID"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(1)

    try:
        process.terminate()
        process.wait(timeout=8)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass
    raise RuntimeError(
        f"llama-server did not become ready within {deadline and 'the configured timeout'} "
        f"({last_error}). Log: {log_path}\n{_tail(log_path)}"
    )


def stop_server(process) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
