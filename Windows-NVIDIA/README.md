# Windows 11 NVIDIA — PaddleOCR Local Web

Custom FastAPI app with two selectable VLM recognition engines in **Parse settings**:

- **Native PaddleOCR-VL · CUDA** — the existing native Paddle GPU route.
- **PaddleOCR-VL GGUF · llama-server / CUDA** — starts a local CUDA-enabled `llama-server` from `llama-server/` on demand.

Paddle handles layout and preprocessing on CUDA for either choice. The app stops the managed llama-server when the app exits or when a new run switches back to native inference. Progress/checkpoints, resume, Markdown/JSON/layout outputs, footnote separation, and configurable auxiliary labels (headers, footers, footnotes, etc.) are shared by both engines.

## Offline Python setup

1. Install Python 3.12 and a compatible NVIDIA driver on the target using offline installers.
2. On an internet-connected Windows/NVIDIA/Python 3.12 machine, populate `packages/` with the full wheelhouse:

   ```powershell
   py -3.12 -m pip download --dest packages -r requirements.txt
   ```

Transfer the complete variant folder to the target. The launcher installs exclusively from `packages/` using `--no-index` and `requirements-offline.txt`; it does not call package indexes.

## Models and llama-server files

Add the local Paddle models beside `app.py`:

- `models/PP-DocLayoutV3/inference.pdiparams`
- `models/PP-LCNet_x1_0_doc_ori/inference.pdiparams`
- `models/UVDoc/inference.pdiparams`
- `models/PaddleOCR-VL-1.6/model.safetensors` (native choice only)

For the llama-server choice, use a **Windows NVIDIA CUDA build**. Put its extracted files under `llama-server/`; the app searches that folder recursively for `llama-server.exe` (or `llama-server`) and adds the executable directory to `PATH` so side-by-side DLLs can be found. Place the GGUF model and its matching multimodal projector here:

- `models/PaddleOCR-VL-1.6-GGUF/model.gguf`
- `models/PaddleOCR-VL-1.6-GGUF/mmproj-model.gguf`

The llama-server executable, GGUF weights, projector, and Python wheelhouse are not included in this archive. Do not use a CPU-only build if you expect CUDA acceleration.

## Launch and llama-server defaults

Run `run.bat` and open `http://127.0.0.1:7860`. Native CUDA is the default choice. The llama-server sidecar starts only when selected and needed; its default is `127.0.0.1:8111`, alias `PaddleOCR-VL-1.6-GGUF`, `-ngl 99`, and temperature 0.

Optional environment overrides: `PADDLEOCR_LLAMA_SERVER_BIN`, `PADDLEOCR_LLAMA_SERVER_PORT`, `PADDLEOCR_LLAMA_MODEL_NAME`, `PADDLEOCR_LLAMA_N_GPU_LAYERS`, `PADDLEOCR_LLAMA_TEMPERATURE`, and `PADDLEOCR_LLAMA_START_TIMEOUT`.

## Progress, output, and resume

Progress is estimated within the active page; completed-page counts are exact. Outputs and page checkpoints are saved under `outputs/`. Keep that directory and re-upload the identical input with the same settings and **Resume completed pages** enabled to continue. Markdown is text-first and does not guarantee preservation of page columns.

Check `outputs/llama-server.log` for local VLM startup errors and the app terminal for FastAPI/Paddle logs. Do not expose the unauthenticated local app on an untrusted network. GPU inference on Windows must be verified on the target machine.
