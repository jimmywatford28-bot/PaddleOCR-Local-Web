# PaddleOCR Local Web — three platform variants

This bundle contains three standalone custom FastAPI apps with a shared frontend and page-by-page processing pipeline:

- **Mac-Apple-Silicon** — choose Original PaddleOCR-VL via MLX or PaddleOCR-VL GGUF via a Metal-enabled llama-server. Original MLX remains the fallback; CrispEmbed has been removed.
- **Windows-NVIDIA** — choose native PaddleOCR-VL via CUDA or PaddleOCR-VL GGUF via a CUDA-enabled llama-server.
- **Windows-AMD-Strix-Halo** — one llama-server recognition path using a HIP-enabled build; Paddle layout/preprocessing runs on CPU. This is not PaddlePaddle on ROCm.

Each platform directory is independent and includes its own app/server, frontend, requirements, launcher, model placeholders, and `llama-server/README.txt`. Executables, model weights, multimodal projectors, and target-specific Python wheelhouses are not bundled. See the selected variant's README for exact paths and setup steps.

## llama-server assets shared by the variants

Put the platform-specific executable and any side-by-side libraries under that variant's `llama-server/` directory. The app looks recursively for `llama-server` on macOS or `llama-server.exe`/`llama-server` on Windows. The VLM weights are separate:

- `models/PaddleOCR-VL-1.6-GGUF/model.gguf`
- `models/PaddleOCR-VL-1.6-GGUF/mmproj-model.gguf`

The app auto-starts the selected local llama-server, waits for its OpenAI-compatible `/v1/models` endpoint, and stops the managed process when the app exits or switches engines. Defaults are loopback `127.0.0.1:8111`, alias `PaddleOCR-VL-1.6-GGUF`, `-ngl 99`, and temperature 0. Environment overrides are listed in each variant README.

## Shared app behavior

The frontends include a live/estimated progress indicator and exact completed-page counts. Parse Config exposes page/layout options and per-label controls for headers, footers, page numbers, footnotes, and aside text. Page Markdown/JSON/layout files and combined Markdown are checkpointed in each platform's `outputs/` folder. Re-upload the same source with the same settings and **Resume completed pages** enabled to continue a saved job.

Markdown is text-first; side-by-side page columns may not remain visually aligned. Model outputs and platform GPU execution must be validated on the target hardware. The local web apps do not provide authentication; do not expose them to untrusted networks.
