# Windows 11 AMD Strix Halo — PaddleOCR Local Web

This hybrid profile uses Paddle on **CPU** for layout and preprocessing and a local **HIP-enabled llama-server** for VLM recognition. It is not PaddlePaddle on ROCm. llama-server is the only recognition engine in this variant.

The app starts the local server from `llama-server/` when a parse begins and stops it when the app exits. It preserves page-by-page progress/checkpoints, resume, Markdown/JSON/layout outputs, footnote separation, and configurable auxiliary labels (headers, footers, footnotes, etc.).

## Offline Python setup

1. Install Python 3.12 and the compatible AMD Windows HIP/ROCm runtime using offline installers.
2. Populate `packages/` with the target-specific Python wheelhouse on a connected Windows/Python 3.12 machine:

   ```powershell
   py -3.12 -m pip download --dest packages -r requirements.txt
   ```

Transfer the complete variant folder to the target. `run.bat` installs only from `packages/` using `--no-index` and `requirements-offline.txt`.

## Models and llama-server files

Add the Paddle layout/preprocessing models beside `app.py`:

- `models/PP-DocLayoutV3/inference.pdiparams`
- `models/PP-LCNet_x1_0_doc_ori/inference.pdiparams`
- `models/UVDoc/inference.pdiparams`

For VLM recognition, download a **Windows HIP-enabled llama-server build** and put its extracted files in `llama-server/`. The app searches recursively for `llama-server.exe` (or `llama-server`) and adds the executable directory to `PATH` to find side-by-side DLLs. Confirm your build actually uses the AMD GPU; a CPU build will run but will not accelerate VLM recognition.

Place the GGUF model and matching multimodal projector here:

- `models/PaddleOCR-VL-1.6-GGUF/model.gguf`
- `models/PaddleOCR-VL-1.6-GGUF/mmproj-model.gguf`

The server binary, GGUF files, projector, and Python wheelhouse are not bundled.

## Launch and server settings

Run `run.bat` and open `http://127.0.0.1:7860`. Paddle layout/preprocessing is forced to CPU. llama-server defaults to `127.0.0.1:8111`, alias `PaddleOCR-VL-1.6-GGUF`, `-ngl 99`, and temperature 0.

Optional environment overrides: `PADDLEOCR_LLAMA_SERVER_BIN`, `PADDLEOCR_LLAMA_SERVER_PORT`, `PADDLEOCR_LLAMA_MODEL_NAME`, `PADDLEOCR_LLAMA_N_GPU_LAYERS`, `PADDLEOCR_LLAMA_TEMPERATURE`, and `PADDLEOCR_LLAMA_START_TIMEOUT`.

## Progress, output, and resume

Progress is estimated within the active page; completed-page counts are exact. Outputs and checkpoints are written under `outputs/`. Keep that directory and re-upload the identical input with the same settings and **Resume completed pages** enabled to continue. Markdown is text-first and does not guarantee preservation of page columns.

Inspect `outputs/llama-server.log` for VLM server errors. Do not expose the unauthenticated local app on an untrusted network. HIP/GPU execution needs to be verified on the target system.
