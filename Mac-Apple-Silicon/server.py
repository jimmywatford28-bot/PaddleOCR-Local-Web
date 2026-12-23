"""Local PaddleOCR-VL web app (FastAPI + custom HTML, no Gradio)."""
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

# Keep inference offline. Configure the ROCm profile with
# Recognition engines are local: the app manages llama-server when that option is selected.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("PADDLE_PDX_OFFLINE", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
STAGING = OUTPUTS / ".staging"
WEB = ROOT / "web"
OUTPUTS.mkdir(exist_ok=True)
STAGING.mkdir(exist_ok=True)

LAYOUT_DIR = MODELS / "PP-DocLayoutV3"
VLM_DIR = MODELS / "PaddleOCR-VL-1.6"
ORI_DIR = MODELS / "PP-LCNet_x1_0_doc_ori"
UNWARP_DIR = MODELS / "UVDoc"
from llama_server_runtime import asset_paths as _llama_asset_paths, asset_state as _llama_asset_state
from llama_server_runtime import start_server as _start_llama_server

LLAMA_PLATFORM = "mac"

app = FastAPI(title="PaddleOCR · Local Document Parsing", docs_url=None, redoc_url=None)
app.mount("/assets", StaticFiles(directory=str(WEB)), name="assets")

_JOBS = {}
_JOBS_LOCK = threading.RLock()
_PIPELINES = {}
_PIPELINES_LOCK = threading.Lock()
_PROCESS_LOCK = threading.Lock()
_ENGINE_LOCK = threading.RLock()
_ENGINE_PROCESS = None
_ENGINE_KIND = None
_ENGINE_SERVER_URL = None
_ENGINE_MODEL_NAME = None


def _backend(engine="original"):
    return "llama-cpp-server" if engine == "llama-server" else "mlx-vlm-server"


def _model_checks(engine="original"):
    checks = {
        "PP-DocLayoutV3": LAYOUT_DIR / "inference.pdiparams",
        "PP-LCNet_x1_0_doc_ori": ORI_DIR / "inference.pdiparams",
        "UVDoc": UNWARP_DIR / "inference.pdiparams",
    }
    if engine == "llama-server":
        checks.update(_llama_asset_paths(ROOT, LLAMA_PLATFORM))
    else:
        checks["PaddleOCR-VL-1.6 MLX model"] = VLM_DIR / "model.safetensors"
    return checks


def _model_state(engine):
    checks = _model_checks(engine)
    missing = [name for name, path in checks.items() if not path.is_file()]
    if engine == "llama-server":
        missing.extend(_llama_asset_state(ROOT, LLAMA_PLATFORM)["missing"])
        missing = list(dict.fromkeys(missing))
    return {"id": engine, "ready": not missing, "missing": missing}


def _port_open(port):
    with socket.socket() as sock:
        sock.settimeout(0.25)
        try:
            sock.connect(("127.0.0.1", int(port)))
            return True
        except OSError:
            return False


def _stop_engine_process():
    global _ENGINE_PROCESS, _ENGINE_KIND, _ENGINE_SERVER_URL, _ENGINE_MODEL_NAME
    process = _ENGINE_PROCESS
    _ENGINE_PROCESS = None
    _ENGINE_KIND = None
    _ENGINE_SERVER_URL = None
    _ENGINE_MODEL_NAME = None
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)
    with _PIPELINES_LOCK:
        _PIPELINES.clear()


def _probe_model_id(url):
    # Callers may pass either an OpenAI base URL (ending in /v1) or a server
    # origin (as used by mlx-vlm). Avoid producing the invalid /v1/v1/models.
    base = url.rstrip("/")
    models_url = base + "/models" if base.endswith("/v1") else base + "/v1/models"
    with urllib.request.urlopen(models_url, timeout=2) as response:
        payload = json.loads(response.read().decode("utf-8"))
    entries = payload.get("data", []) if isinstance(payload, dict) else []
    return str(entries[0].get("id")) if entries and isinstance(entries[0], dict) and entries[0].get("id") else None


def _ensure_engine_server(engine):
    """Start exactly one local VLM process, lazily, for the selected engine."""
    global _ENGINE_PROCESS, _ENGINE_KIND, _ENGINE_SERVER_URL, _ENGINE_MODEL_NAME
    with _ENGINE_LOCK:
        if _ENGINE_PROCESS is not None and _ENGINE_PROCESS.poll() is None and _ENGINE_KIND == engine:
            return (_backend(engine), _ENGINE_SERVER_URL, _ENGINE_MODEL_NAME)
        if _ENGINE_PROCESS is not None:
            _stop_engine_process()

        state = _model_state(engine)
        if not state["ready"]:
            raise RuntimeError(
                f"{engine} model/runtime is not ready: " + ", ".join(state["missing"])
            )

        if engine == "llama-server":
            process, base_url, model_name, log_path = _start_llama_server(ROOT, OUTPUTS, LLAMA_PLATFORM)
            _ENGINE_PROCESS = process
            _ENGINE_KIND = engine
            _ENGINE_SERVER_URL = base_url
            _ENGINE_MODEL_NAME = model_name
            print(f"[engine] llama-server ready at {base_url} (model={model_name}, log={log_path})", flush=True)
            return (_backend(engine), base_url, model_name)

        port = 8111
        base_url = f"http://127.0.0.1:{port}/"
        mlx_server = Path(sys.prefix) / "bin" / "mlx_vlm.server"
        if not mlx_server.is_file():
            raise RuntimeError(
                f"MLX-VLM server command not found in this app environment: {mlx_server}. "
                "Reinstall mlx-vlm from packages/ using this app's .venv/bin/python."
            )
        command = [str(mlx_server), "--model", str(VLM_DIR), "--port", str(port)]
        if _port_open(port):
            raise RuntimeError(f"Port {port} is already in use by an unmanaged process; close it and retry.")
        log_path = OUTPUTS / "mlx-vlm.log"
        print(f"[engine] Starting Original MLX server: {command[0]} on port {port}", flush=True)
        log_file = open(log_path, "ab", buffering=0)
        try:
            process = subprocess.Popen(command, cwd=str(ROOT), env=os.environ.copy(),
                                       stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
        except Exception:
            log_file.close()
            raise
        log_file.close()
        _ENGINE_PROCESS = process
        _ENGINE_KIND = engine
        _ENGINE_SERVER_URL = base_url
        _ENGINE_MODEL_NAME = str(VLM_DIR)

        deadline = time.monotonic() + 180
        last_error = "not ready"
        while time.monotonic() < deadline:
            if process.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:] if log_path.exists() else ""
                _stop_engine_process()
                raise RuntimeError(f"Original MLX server exited during startup. Log: {log_path}. {tail}")
            try:
                _probe_model_id(base_url)
                return (_backend(engine), base_url, _ENGINE_MODEL_NAME)
            except Exception as exc:
                last_error = str(exc)
                time.sleep(1)
        _stop_engine_process()
        raise RuntimeError(f"Original MLX server did not become ready within 180 seconds ({last_error}). Check {log_path}.")


@app.on_event("shutdown")
def _stop_local_vlm_on_shutdown():
    _stop_engine_process()


def _safe_name(name):
    name = Path(name or "document").name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-") or "document"


def _safe_stem(name):
    return _safe_name(Path(name).stem)[:72] or "document"


def _hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _settings(raw):
    defaults = {
        "device": os.environ.get("PADDLEOCR_DEFAULT_DEVICE", "cpu"), "vlm_engine": os.environ.get("PADDLEOCR_DEFAULT_ENGINE", "original"), "threshold": 0.30, "pdf_scale": 2.0,
        "orientation": False, "unwarping": False, "charts": False,
        "seals": True, "ocr_images": False, "include_page_numbers": True,
        "auxiliary": {"header": False, "header_image": False, "footer": True,
                      "footer_image": False, "page_number": True,
                      "footnote": True, "aside_text": False},
        "layout_analysis": True, "merge_tables_across_pages": True,
        "paragraph_title_level": True, "resume": True,
    }
    try:
        supplied = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"Invalid settings JSON: {exc}")
    for key in defaults:
        if key != "auxiliary" and key in supplied:
            defaults[key] = supplied[key]
    auxiliary_defaults = defaults["auxiliary"]
    supplied_aux = supplied.get("auxiliary", {})
    if not isinstance(supplied_aux, dict):
        raise HTTPException(400, "auxiliary settings must be an object")
    for key in auxiliary_defaults:
        if key in supplied_aux:
            auxiliary_defaults[key] = bool(supplied_aux[key])
    if "auxiliary" not in supplied and "include_page_numbers" in supplied:
        auxiliary_defaults["page_number"] = bool(supplied["include_page_numbers"])
    defaults["include_page_numbers"] = auxiliary_defaults["page_number"]
    if defaults["device"] not in ("cpu", "gpu:0"):
        raise HTTPException(400, "Device must be cpu or gpu:0")
    if defaults["vlm_engine"] not in ("original", "llama-server"):
        raise HTTPException(400, "Recognition engine must be original or llama-server")
    defaults["threshold"] = min(0.9, max(0.1, float(defaults["threshold"])))
    defaults["pdf_scale"] = min(3.0, max(1.0, float(defaults["pdf_scale"])))
    for key in ("orientation", "unwarping", "charts", "seals", "ocr_images", "include_page_numbers", "layout_analysis", "merge_tables_across_pages", "paragraph_title_level", "resume"):
        defaults[key] = bool(defaults[key])
    return defaults


def _asset_ready(path):
    return Path(path).exists()


def _page_dir(job_dir, page_number):
    return Path(job_dir) / f"page_{page_number:04d}"


def _page_complete(job_dir, page_number):
    page = _page_dir(job_dir, page_number)
    return (page / ".complete").exists() and (page / f"page_{page_number:04d}.md").exists() and (page / f"page_{page_number:04d}.json").exists()


def _completed_pages(job_dir):
    completed = []
    for page in sorted(Path(job_dir).glob("page_[0-9][0-9][0-9][0-9]")):
        try:
            number = int(page.name.split("_")[-1])
        except ValueError:
            continue
        if _page_complete(job_dir, number):
            completed.append(number)
    return completed


def _load_pipeline(settings):
    engine = settings.get("vlm_engine", "original")
    checks = _model_checks(engine)
    missing = [name for name, marker in checks.items() if not _asset_ready(marker)]
    if missing:
        raise RuntimeError(
            "Missing local model/runtime assets for " + engine + ": " + ", ".join(missing)
        )
    from paddleocr import PaddleOCRVL

    backend, server_url, server_model = _ensure_engine_server(engine)
    key = (
        engine, backend, server_url, server_model, settings["device"], settings["orientation"],
        settings["unwarping"], settings["charts"], settings["seals"],
        settings["ocr_images"], settings["threshold"], settings["include_page_numbers"],
        settings["layout_analysis"], settings["merge_tables_across_pages"],
        settings["paragraph_title_level"], tuple(sorted(settings["auxiliary"].items())),
    )
    with _PIPELINES_LOCK:
        if key in _PIPELINES:
            return _PIPELINES[key]

        pipeline = PaddleOCRVL(
            pipeline_version="v1.6",
            device=settings["device"],
            layout_detection_model_name="PP-DocLayoutV3",
            layout_detection_model_dir=str(LAYOUT_DIR),
            vl_rec_backend=backend,
            vl_rec_server_url=server_url,
            vl_rec_api_model_name=server_model,
            vl_rec_max_concurrency=1,
            doc_orientation_classify_model_name="PP-LCNet_x1_0_doc_ori",
            doc_orientation_classify_model_dir=str(ORI_DIR),
            doc_unwarping_model_name="UVDoc",
            doc_unwarping_model_dir=str(UNWARP_DIR),
            use_doc_orientation_classify=settings["orientation"],
            use_doc_unwarping=settings["unwarping"],
            use_layout_detection=settings["layout_analysis"],
            use_chart_recognition=settings["charts"],
            use_seal_recognition=settings["seals"],
            use_ocr_for_image_block=settings["ocr_images"],
            format_block_content=True,
            merge_layout_blocks=True,
            markdown_ignore_labels=[label for label, enabled in {
                "header": settings["auxiliary"]["header"],
                "header_image": settings["auxiliary"]["header_image"],
                "footer": settings["auxiliary"]["footer"],
                "footer_image": settings["auxiliary"]["footer_image"],
                "number": settings["auxiliary"]["page_number"],
                "footnote": settings["auxiliary"]["footnote"],
                "aside_text": settings["auxiliary"]["aside_text"],
            }.items() if not enabled],
            layout_threshold=settings["threshold"],
            use_queues=False,
        )
        _PIPELINES[key] = pipeline
        return pipeline


def _set_job(job_id, **updates):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job.update(updates)
            job["updated"] = datetime.now().isoformat(timespec="seconds")


def _page_count(path):
    if Path(path).suffix.lower() != ".pdf":
        return 1
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(path))
        try:
            return len(doc)
        finally:
            doc.close()
    except ImportError:
        try:
            import fitz
            doc = fitz.open(str(path))
            count = len(doc)
            doc.close()
            return count
        except ImportError as exc:
            raise RuntimeError("PDF support requires pypdfium2 or PyMuPDF. Install pypdfium2.") from exc


def _iter_pdf_images(path, scale, completed, temp_dir):
    """Yield page number, raster path (None for checkpointed pages), and count."""
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(path))
        total = len(doc)
        try:
            for index in range(total):
                number = index + 1
                if number in completed:
                    yield number, None, total
                    continue
                out = Path(temp_dir) / f"page_{number:04d}.png"
                doc[index].render(scale=float(scale)).to_pil().save(out, format="PNG")
                yield number, out, total
        finally:
            doc.close()
        return
    except ImportError:
        pass

    import fitz
    doc = fitz.open(str(path))
    total = len(doc)
    try:
        matrix = fitz.Matrix(float(scale), float(scale))
        for index in range(total):
            number = index + 1
            if number in completed:
                yield number, None, total
                continue
            out = Path(temp_dir) / f"page_{number:04d}.png"
            doc[index].get_pixmap(matrix=matrix, alpha=False).save(str(out))
            yield number, out, total
    finally:
        doc.close()


def _collect_files(folder, suffixes):
    folder = Path(folder)
    paths = []
    if not folder.exists():
        return paths
    for suffix in suffixes:
        paths.extend(folder.rglob(f"*{suffix}"))
    return sorted(set(paths))


def _append_layout_link(md_path, page_dir):
    visual_dir = Path(page_dir) / "visualization"
    visuals = _collect_files(visual_dir, (".png", ".jpg", ".jpeg", ".webp"))
    layout = next((p for p in visuals if "layout_det_res" in p.name.lower()), None)
    if layout:
        relative = layout.relative_to(Path(md_path).parent).as_posix()
        with open(md_path, "a", encoding="utf-8") as f:
            f.write(f"\n\n---\n\n**Detected page layout**\n\n![Detected page layout]({quote(relative, safe='/._-')})\n")


def _save_result(result, page_dir, page_number, settings):
    page_dir = Path(page_dir)
    page_dir.mkdir(parents=True, exist_ok=True)
    visual_dir = page_dir / "visualization"
    visual_dir.mkdir(exist_ok=True)
    result.save_to_json(save_path=str(page_dir))
    result.save_to_markdown(save_path=str(page_dir))
    try:
        result.save_to_img(save_path=str(visual_dir))
    except Exception:
        pass

    md_target = page_dir / f"page_{page_number:04d}.md"
    json_target = page_dir / f"page_{page_number:04d}.json"
    md_sources = _collect_files(page_dir, (".md",))
    json_sources = _collect_files(page_dir, (".json",))
    if not md_sources or not json_sources:
        raise RuntimeError("PaddleOCR did not save both Markdown and JSON for this page.")
    md_source, json_source = md_sources[0], json_sources[0]
    if md_source.resolve() != md_target.resolve():
        if md_target.exists():
            md_target.unlink()
        md_source.replace(md_target)
    if json_source.resolve() != json_target.resolve():
        if json_target.exists():
            json_target.unlink()
        json_source.replace(json_target)
    if settings.get("paragraph_title_level", True):
        _apply_title_levels(md_target, json_target)
    if settings.get("auxiliary", {}).get("footnote", True):
        _separate_footnotes(md_target, json_target)
    _append_layout_link(md_target, page_dir)
    (page_dir / ".complete").write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
    return md_target


def _normalize_heading(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def _apply_title_levels(md_path, json_path):
    """Use detected title labels to retain a readable Markdown heading hierarchy."""
    try:
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        entries = data.get("parsing_res_list", []) if isinstance(data, dict) else []
        title_levels = {}
        label_depth = {
            "doc_title": 1, "title": 1, "paragraph_title": 2,
            "section_title": 3, "heading": 2,
        }
        for item in entries:
            if not isinstance(item, dict):
                continue
            label = str(item.get("block_label", "")).lower()
            content = _normalize_heading(item.get("block_content", ""))
            if content and label in label_depth:
                title_levels[content] = min(title_levels.get(content, 6), label_depth[label])
        if not title_levels:
            return
        lines = Path(md_path).read_text(encoding="utf-8", errors="replace").splitlines()
        updated = []
        for line in lines:
            key = _normalize_heading(re.sub(r"^\s{0,3}#{1,6}\s*", "", line))
            depth = title_levels.get(key)
            if depth and line.strip() and not re.match(r"^\s*#{1,6}\s", line):
                line = "#" * depth + " " + line.lstrip()
            updated.append(line)
        Path(md_path).write_text("\n".join(updated).rstrip() + "\n", encoding="utf-8")
    except Exception:
        # Formatting is best-effort; raw OCR markdown remains the authoritative result.
        return


def _separate_footnotes(md_path, json_path):
    """Move detected footnote blocks out of page body into a dedicated section."""
    try:
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        entries = data.get("parsing_res_list", []) if isinstance(data, dict) else []
        notes = []
        seen = set()
        for item in entries:
            if not isinstance(item, dict) or str(item.get("block_label", "")).lower() != "footnote":
                continue
            content = re.sub(r"\s+", " ", str(item.get("block_content", ""))).strip()
            key = content.casefold()
            if content and key not in seen:
                notes.append(content)
                seen.add(key)
        if not notes:
            return

        text = Path(md_path).read_text(encoding="utf-8", errors="replace")
        prior_section = re.search(r"\n\n---\n\n## Footnotes\s*\n", text, flags=re.IGNORECASE)
        main = text[:prior_section.start()] if prior_section else text
        for note in notes:
            pieces = [re.escape(part) for part in re.split(r"\s+", note.strip()) if part]
            if pieces:
                pattern = re.compile(r"(?<!\w)" + r"\s+".join(pieces) + r"(?!\w)", re.IGNORECASE)
                matches = list(pattern.finditer(main))
                if matches:
                    match = matches[-1]
                    main = main[:match.start()] + main[match.end():]
        lines = []
        blank = False
        for line in main.splitlines():
            if re.fullmatch(r"\s*(?:[-*+]\s*|\d+[.)]\s*)", line):
                continue
            if not line.strip():
                if blank:
                    continue
                blank = True
            else:
                blank = False
            lines.append(line.rstrip())
        main = "\n".join(lines).strip()
        main = re.sub(r"(?im)^\s*#{1,6}\s*footnotes?\s*$", "", main).rstrip()
        section = "\n\n---\n\n## Footnotes\n\n" + "\n\n".join(notes)
        Path(md_path).write_text((main + section).lstrip() + "\n", encoding="utf-8")
    except Exception:
        # Keep the original Markdown if best-effort footnote formatting fails.
        return

def _strip_layout_footer(md_path):
    text = Path(md_path).read_text(encoding="utf-8", errors="replace")
    return re.split(r"\n\n---\n\n\*\*Detected page layout\*\*", text, maxsplit=1)[0].strip()


def _table_tail(text):
    lines = text.splitlines()
    end = len(lines)
    while end and not lines[end - 1].strip():
        end -= 1
    start = end
    while start and "|" in lines[start - 1]:
        start -= 1
    block = lines[start:end]
    if len(block) >= 2 and any(re.search(r"\|?\s*:?-{3,}:?\s*\|", line) for line in block):
        return lines[:start], block
    return lines, None


def _table_head(text):
    lines = text.splitlines()
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    end = start
    while end < len(lines) and "|" in lines[end]:
        end += 1
    block = lines[start:end]
    if len(block) >= 2 and any(re.search(r"\|?\s*:?-{3,}:?\s*\|", line) for line in block):
        return lines[:start], block, lines[end:]
    return [], None, lines


def _merge_adjacent_page_tables(previous, current):
    left_prefix, left_table = _table_tail(previous)
    right_prefix, right_table, right_rest = _table_head(current)
    if not left_table or not right_table:
        return None
    left_header = _normalize_heading(left_table[0].replace("|", " "))
    right_header = _normalize_heading(right_table[0].replace("|", " "))
    if left_header != right_header:
        return None
    # Suppress the repeated heading row and separator from the next page.
    right_data = right_table[2:] if len(right_table) > 1 else []
    merged = left_prefix + left_table + right_data
    result = "\n".join(merged).rstrip()
    rest = "\n".join(right_rest).strip()
    if rest:
        result += "\n\n" + rest
    return result


def _write_combined(job_dir, settings=None):
    settings = settings or {}
    sections = []
    for number in _completed_pages(job_dir):
        md_path = _page_dir(job_dir, number) / f"page_{number:04d}.md"
        text = _strip_layout_footer(md_path)
        if settings.get("merge_tables_across_pages") and sections:
            previous_number, previous_text = sections[-1]
            merged = _merge_adjacent_page_tables(previous_text, text)
            if merged is not None:
                sections[-1] = (previous_number, merged)
                continue
        sections.append((number, text))
    if sections:
        rendered = [f"## Page {number}\n\n{text}" if text else f"## Page {number}" for number, text in sections]
        (Path(job_dir) / "combined.md").write_text("\n\n---\n\n".join(rendered) + "\n", encoding="utf-8")


def _make_zip(job, zip_path):
    temp_zip = Path(zip_path).with_suffix(".tmp")
    with zipfile.ZipFile(temp_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        for item in job["items"]:
            root = Path(item["job_dir"])
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if path.is_file() and path.name != ".complete":
                    archive.write(path, arcname=f"{_safe_stem(item['name'])}/{path.relative_to(root)}")
    temp_zip.replace(zip_path)


def _job_snapshot(job):
    docs = []
    for index, item in enumerate(job["items"]):
        root = Path(item["job_dir"])
        page_entries = []
        for number in _completed_pages(root):
            page_dir = _page_dir(root, number)
            page_entries.append({
                "number": number,
                "markdown": f"/api/jobs/{job['id']}/file/{index}/page_{number:04d}/page_{number:04d}.md",
                "json": f"/api/jobs/{job['id']}/file/{index}/page_{number:04d}/page_{number:04d}.json",
                "visuals": [
                    f"/api/jobs/{job['id']}/file/{index}/{p.relative_to(root).as_posix()}"
                    for p in _collect_files(page_dir / "visualization", (".png", ".jpg", ".jpeg", ".webp"))
                ],
            })
        docs.append({
            "name": item["name"], "total_pages": item["total_pages"],
            "completed_pages": len(_completed_pages(root)), "status": item["status"],
            "combined": f"/api/jobs/{job['id']}/file/{index}/combined.md",
            "pages": page_entries,
            "error": item.get("error"),
        })
    return {
        "id": job["id"], "status": job["status"], "message": job.get("message", ""),
        "completed_pages": job.get("completed_pages", 0), "total_pages": job.get("total_pages", 0),
        "current_file": job.get("current_file"), "current_page": job.get("current_page"),
        "progress": job.get("progress", 0), "docs": docs,
        "zip_url": f"/api/jobs/{job['id']}/zip" if job.get("zip_path") and Path(job["zip_path"]).exists() else None,
        "settings": job["settings"], "updated": job.get("updated"),
    }


def _refresh_cached_markdown(job_dir, settings):
    """Apply Markdown-only formatting updates to checkpoints without rerunning OCR."""
    for number in _completed_pages(job_dir):
        page_dir = _page_dir(job_dir, number)
        md_path = page_dir / f"page_{number:04d}.md"
        json_path = page_dir / f"page_{number:04d}.json"
        if not md_path.is_file() or not json_path.is_file():
            continue
        body = _strip_layout_footer(md_path)
        md_path.write_text(body + "\n", encoding="utf-8")
        if settings.get("paragraph_title_level", True):
            _apply_title_levels(md_path, json_path)
        if settings.get("auxiliary", {}).get("footnote", True):
            _separate_footnotes(md_path, json_path)
        _append_layout_link(md_path, page_dir)


def _process_one(job, item, pipeline):
    input_path = Path(item["source"])
    job_dir = Path(item["job_dir"])
    completed = set(_completed_pages(job_dir))
    total = item["total_pages"]
    if completed:
        _refresh_cached_markdown(job_dir, job["settings"])
        _write_combined(job_dir, job["settings"])

    def run_page(number, image_path):
        if job["cancel"].is_set():
            return False
        if image_path is None:
            _set_job(job["id"], current_file=item["name"], current_page=number,
                     message=f"Page {number} already saved · skipping")
            return True
        page_dir = _page_dir(job_dir, number)
        if page_dir.exists() and not _page_complete(job_dir, number):
            shutil.rmtree(page_dir)
        _set_job(job["id"], status="running", current_file=item["name"], current_page=number,
                 message=f"Parsing page {number} of {total}")
        print(
            f"[job {job['id']}] Predict start: engine={job['settings'].get('vlm_engine', 'original')} "
            f"file={item['name']} page={number} input={image_path}",
            flush=True,
        )
        results = list(pipeline.predict(str(image_path)))
        if not results:
            raise RuntimeError(f"Pipeline returned no result for page {number}.")
        print(f"[job {job['id']}] Predict returned {len(results)} result(s) for page {number}", flush=True)
        _save_result(results[0], page_dir, number, job["settings"])
        _write_combined(job_dir, job["settings"])
        job["completed_pages"] += 1
        job["progress"] = job["completed_pages"] / max(job["total_pages"], 1)
        return True

    if input_path.suffix.lower() != ".pdf":
        run_page(1, None if 1 in completed else input_path)
        return
    with tempfile.TemporaryDirectory(prefix="ocr_pdf_") as temp_dir:
        for number, image_path, _ in _iter_pdf_images(input_path, job["settings"]["pdf_scale"], completed, temp_dir):
            if job["cancel"].is_set():
                break
            run_page(number, image_path)


def _worker(job):
    if not _PROCESS_LOCK.acquire(blocking=False):
        _set_job(job["id"], status="queued", message="Another OCR run is active; this run is queued.")
        _PROCESS_LOCK.acquire()
    try:
        _set_job(job["id"], status="running", message="Loading local OCR pipeline")
        pipeline = _load_pipeline(job["settings"])
        for item in job["items"]:
            if job["cancel"].is_set():
                break
            item["status"] = "running"
            try:
                _process_one(job, item, pipeline)
                item["status"] = "paused" if job["cancel"].is_set() else "complete"
            except Exception as exc:
                item["status"] = "error"
                item["error"] = str(exc)
                job["message"] = f"{item['name']}: {exc}"
                print(
                    f"[job {job['id']}] ERROR file={item['name']} engine={job['settings'].get('vlm_engine', 'original')}: {exc}\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
        if job.get("zip_path"):
            _make_zip(job, job["zip_path"])
        if job["cancel"].is_set():
            _set_job(job["id"], status="paused", message="Paused safely at a page boundary. Re-upload the same file and resume to continue.")
        elif any(item["status"] == "error" for item in job["items"]):
            _set_job(job["id"], status="completed_with_errors", message="Finished available pages; failed pages can be retried by resuming.")
        else:
            _set_job(job["id"], status="complete", message="All selected pages are saved.")
    except Exception as exc:
        print(f"[job {job['id']}] FATAL engine={job['settings'].get('vlm_engine', 'original')}: {exc}\n{traceback.format_exc()}", flush=True)
        _set_job(job["id"], status="failed", message=str(exc))
        for item in job["items"]:
            if item["status"] == "queued":
                item["status"] = "error"
                item["error"] = str(exc)
    finally:
        _PROCESS_LOCK.release()
        for item in job["items"]:
            source = Path(item["source"])
            try:
                source.unlink(missing_ok=True)
            except Exception:
                pass
        shutil.rmtree(STAGING / job["id"], ignore_errors=True)
        with _JOBS_LOCK:
            job["updated"] = datetime.now().isoformat(timespec="seconds")


def _valid_file_path(job, doc_index, relative):
    if doc_index < 0 or doc_index >= len(job["items"]):
        raise HTTPException(404, "Document not found")
    root = Path(job["items"][doc_index]["job_dir"]).resolve()
    target = (root / relative).resolve()
    if root not in target.parents and target != root:
        raise HTTPException(400, "Invalid artifact path")
    if not target.is_file():
        raise HTTPException(404, "Artifact not found")
    return target


@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse(WEB / "index.html")


@app.get("/api/config")
def config():
    default_engine = os.environ.get("PADDLEOCR_DEFAULT_ENGINE", "original").strip().lower()
    if default_engine not in ("original", "llama-server"):
        default_engine = "original"
    states = {
        "original": _model_state("original"),
        "llama-server": _model_state("llama-server"),
    }
    states["original"]["label"] = "PaddleOCR-VL Original · MLX"
    states["llama-server"]["label"] = "PaddleOCR-VL GGUF · llama-server / Metal"
    selected_state = states[default_engine]
    return {
        "backend": _backend(default_engine),
        "default_engine": default_engine,
        "default_device": "cpu",
        "server_url": _ENGINE_SERVER_URL,
        "models_ready": selected_state["ready"],
        "missing_models": selected_state["missing"],
        "engines": states,
        "engine_running": _ENGINE_KIND,
        "requirements": "Local layout models and the selected recognition engine are read from models/ and llama-server/.",
    }


@app.post("/api/engine")
async def select_engine(request: Request):
    payload = await request.json()
    engine = str(payload.get("engine", "")).strip().lower()
    if engine not in ("original", "llama-server"):
        raise HTTPException(400, "Engine must be original or llama-server")
    if _PROCESS_LOCK.locked():
        raise HTTPException(409, "Wait for the active parse to finish before switching engines.")
    with _ENGINE_LOCK:
        if _ENGINE_KIND != engine:
            _stop_engine_process()
    return {"engine": engine, "running": _ENGINE_PROCESS is not None and _ENGINE_PROCESS.poll() is None}


@app.post("/api/jobs")
async def create_job(files: list[UploadFile] = File(...), settings_json: str = Form("{}")):
    settings = _settings(settings_json)
    if not files:
        raise HTTPException(400, "Select at least one PDF or image.")
    job_id = uuid4().hex[:12]
    stage = STAGING / job_id
    stage.mkdir(parents=True, exist_ok=True)
    items = []
    total_pages = 0
    config_text = json.dumps({k: v for k, v in settings.items() if k != "resume"}, sort_keys=True, separators=(",", ":"))
    selected_engine = settings["vlm_engine"]
    selected_model_path = str(_llama_asset_paths(ROOT, LLAMA_PLATFORM)["GGUF VLM model"] if selected_engine == "llama-server" else VLM_DIR)
    config_text += "|" + _backend(selected_engine) + "|" + selected_model_path
    try:
        for index, upload in enumerate(files):
            name = _safe_name(upload.filename or f"document_{index + 1}")
            target = stage / f"{index:03d}_{name}"
            digest = hashlib.sha256()
            with open(target, "wb") as out:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    out.write(chunk)
            file_fingerprint = hashlib.sha256((digest.hexdigest() + config_text).encode()).hexdigest()[:14]
            stable_dir = OUTPUTS / f"{_safe_stem(name)}_{file_fingerprint}"
            if not settings["resume"] and stable_dir.exists():
                shutil.rmtree(stable_dir)
            stable_dir.mkdir(parents=True, exist_ok=True)
            page_total = _page_count(target)
            completed = len(_completed_pages(stable_dir))
            total_pages += page_total
            items.append({
                "name": name, "source": str(target), "job_dir": str(stable_dir),
                "total_pages": page_total, "status": "queued", "error": None,
                "previous_completed": completed,
            })
        existing_done = sum(item["previous_completed"] for item in items)
        total_pages = sum(item["total_pages"] for item in items)
        job = {
            "id": job_id, "status": "queued", "message": "Queued for OCR",
            "settings": settings, "items": items, "total_pages": total_pages,
            "completed_pages": existing_done, "progress": existing_done / max(total_pages, 1),
            "current_file": None, "current_page": None, "cancel": threading.Event(),
            "zip_path": str(OUTPUTS / f"PaddleOCR_Run_{job_id}.zip"),
            "created": datetime.now().isoformat(timespec="seconds"),
            "updated": datetime.now().isoformat(timespec="seconds"),
        }
        with _JOBS_LOCK:
            _JOBS[job_id] = job
        threading.Thread(target=_worker, args=(job,), daemon=True).start()
        return _job_snapshot(job)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "This session is no longer in memory. Re-upload the same document to resume saved pages.")
    return _job_snapshot(job)


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    job["cancel"].set()
    return {"ok": True, "message": "Stop requested; the current page will finish before pausing."}


@app.get("/api/jobs/{job_id}/file/{doc_index}/{relative:path}")
def get_artifact(job_id: str, doc_index: int, relative: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found in this server session")
    path = _valid_file_path(job, doc_index, relative)
    return FileResponse(path)


@app.get("/api/jobs/{job_id}/zip")
def get_zip(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None or not job.get("zip_path") or not Path(job["zip_path"]).is_file():
        raise HTTPException(404, "The archive is not ready yet")
    return FileResponse(job["zip_path"], filename=Path(job["zip_path"]).name)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.environ.get("PORT", "7860")), reload=False)
