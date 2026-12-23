# Mac Apple Silicon — PaddleOCR Local Web

Custom FastAPI app for Apple Silicon. Paddle runs layout and page preprocessing on CPU; choose one VLM recognition engine in **Parse settings**:

- **PaddleOCR-VL Original · MLX** — the existing Original MLX route and fallback, unchanged.
- **PaddleOCR-VL GGUF · llama-server / Metal** — the local `llama-server` binary in `llama-server/`, using a GGUF model and matching multimodal projector.

CrispEmbed has been removed from the app. Only the selected recognition service starts when a parse begins. Switching engines or closing the app stops the managed service. Page-by-page progress/checkpoints, resume, Markdown/JSON/layout files, footnote separation, and the auxiliary-label settings remain available for either engine.

## Offline preparation

1. Install Python 3.11 and Xcode Command Line Tools from local installers.
2. Populate `packages/` with the complete macOS arm64 wheelhouse on a connected Mac with Python 3.11:

   ```bash
   python3.11 -m pip download --dest packages -r requirements.txt
   ```

3. Add local Paddle layout/preprocessing models:
   - `models/PP-DocLayoutV3/inference.pdiparams`
   - `models/PP-LCNet_x1_0_doc_ori/inference.pdiparams`
   - `models/UVDoc/inference.pdiparams`
4. For **Original MLX**, put its model files under `models/PaddleOCR-VL-1.6/`, including `model.safetensors`.
5. For **llama-server**, add the Metal-enabled Apple Silicon server build under `llama-server/`. The app searches recursively for an executable named `llama-server`; keep its required dylibs beside it. If needed, make it executable with `chmod +x llama-server/llama-server`.
6. Put the GGUF weights at these exact paths:
   - `models/PaddleOCR-VL-1.6-GGUF/model.gguf`
   - `models/PaddleOCR-VL-1.6-GGUF/mmproj-model.gguf`

The executable and GGUF weights are not bundled. The server starts on demand, binds only to `127.0.0.1:8111`, and uses `-ngl 99`, alias `PaddleOCR-VL-1.6-GGUF`, and temperature 0 by default. Use environment overrides documented below if your build needs different flags.

## Launch and settings

Double-click `start_paddleocr.command`. It creates `.venv`, installs only from `packages/` when needed, starts the local web app, and opens `http://127.0.0.1:7860`. Leave Terminal open while the app runs. Choose Original MLX or llama-server from **Recognition model**.

The default llama-server launch settings are `127.0.0.1:8111`, `-ngl 99`, and temperature 0. Optional environment overrides: `PADDLEOCR_LLAMA_SERVER_BIN`, `PADDLEOCR_LLAMA_SERVER_PORT`, `PADDLEOCR_LLAMA_MODEL_NAME`, `PADDLEOCR_LLAMA_N_GPU_LAYERS`, `PADDLEOCR_LLAMA_TEMPERATURE`, and `PADDLEOCR_LLAMA_START_TIMEOUT`.

## Progress, output, and resume

Progress estimates time within the active page; completed-page counts are exact. Outputs and checkpoints are written under `outputs/`. Keep that folder and re-upload the identical input with identical settings and **Resume completed pages** enabled to continue. Markdown is text-first and may not preserve two-column page geometry.

## Logs and troubleshooting

- `outputs/setup.log` — offline Python dependency installation
- `outputs/webapp.log` — app/server errors
- `outputs/mlx-vlm.log` — Original MLX server
- `outputs/llama-server.log` — llama.cpp server

If llama-server is marked missing, check that the executable and both GGUF files are at the paths above. On macOS, check executable permission and keep required dylibs beside the executable. If startup fails, inspect `outputs/llama-server.log`. This Linux packaging environment cannot run-test Mac Metal inference.
