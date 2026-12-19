<img width="1920" height="1080" alt="images2" src="https://github.com/user-attachments/assets/c180dc79-8ca5-4757-8a51-daa73dc4de58" /># muse-glimmer-1-5-free-desktop

Local desktop workspace and Python CLI companion for **Meta Muse Glimmer 1.5** (`29.6B`/`30B` dense open-weights multimodal model under **Apache 2.0**, native `1M`-token context window, text + image + video perception) powered by **`meta-models/muse-inference`** (`v0.1.0rc6`), ExecuTorch, Ollama, llama.cpp, and Unsloth GGUF builds.

<p align="center">
<img width="1652" height="1244" alt="images1" src="https://github.com/user-attachments/assets/5be80125-1131-4465-9c72-af591b257666" />
<img width="1920" height="1080" alt="images2" src="https://github.com/user-attachments/assets/3e071265-2983-46a1-80ff-a7b236636639" />


## Dense 30B Multimodal Architecture and 1M Context Planner
- **Hardware variant selector**: resolves `metal-int4-text-vision`, `cuda-int4-text-vision`, `cuda-nvfp4-text-vision`, and ROCm 10.0 local profiles via [`variants.py`](files/muse_glimmer/variants.py).
- **1M context window accountant**: budgets text tokens, image tiles, and video frames for single-GPU 24 GB VRAM and unified-memory workstations inside [`context_1m.py`](files/muse_glimmer/context_1m.py).

<p align="center">
<img width="1280" height="720" alt="images3" src="https://github.com/user-attachments/assets/e92e1769-1075-40b2-83eb-310511cdc47b" />
<img width="1280" height="720" alt="images4" src="https://github.com/user-attachments/assets/a4e352df-e2b4-4b1d-8d5d-2ad8f1de977e" />


## Apple Silicon Metal, CUDA 13.2, and ROCm Local Serving
1. Generates ready-to-run `muse-inference pull` / `serve` commands and OpenAI-compatible local endpoint settings (`http://127.0.0.1:8080/v1`) through [`server_bridge.py`](files/muse_glimmer/server_bridge.py).
2. Inspect active hardware profiles from the CLI: `python -m muse_glimmer.cli status --variant metal-int4-text-vision`.
