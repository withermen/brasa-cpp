> [!WARNING]
> **DİKKAT:** Bu repo bir **AI ajanı** tarafından geliştirilmiş olup, kullanırken dikkatli olunmalıdır.
> *(WARNING: This repository was developed by an **AI agent**; please review and use it with caution.)*

# Brasa-CPP (`brasa-cpp`)

**2.3-bit `BRASA-VQ` Compression & `.bcp` (Brasa Compressed Package) Format with Resident CUDA `__dp4a` Kernels, Streaming & Built-in OpenAI-Compatible API Server.**

Works on **Windows (x64)**, **Linux / Ubuntu**, **Google Colab (T4)**, and **Kaggle (T4 x2)**.

## Features
- **`.bcp` Binary Format:** Fast random-access compressed model format replacing `.gguf` for MoE & multimodal models.
- **`BRASA-VQ` (~2.31 bpw):** Shared Expert Anchor (`Q4_G32`) + `0.25%` Salient Outliers (`FP16`) + Double Block-64 Walsh-Hadamard Transform (`FWHT`) + 4D Vector Quantization (`VQ4D`) for **>0.952 cosine similarity**.
- **Resident GPU `__dp4a` Cache (v1.1.0):** Eliminates per-call `cudaMalloc`/PCIe overhead by pinning quantized weights in VRAM with warp-level `INT8×INT4` `__dp4a` kernels.
- **Streaming + OpenAI API Server (v1.1.0):** Built-in `chat_stream()` / `generate_stream()` and zero-dependency `brasa serve` (`/v1/chat/completions`, `/v1/completions`, `/v1/models` with SSE streaming).

## Installation

```bash
pip install brasa-cpp
```

## Quickstart

```python
import brasa

# 1. Load locally or directly from Hugging Face Hub
model = brasa.load("Withermen/moondream3.1-9B-A2B-brasa")

# 2. Stream tokens
for chunk in model.chat_stream([{"role": "user", "content": "Hello!"}]):
    print(chunk, end="", flush=True)
```

## OpenAI-Compatible API Server

```bash
brasa serve ./moondream3.1-9B-A2B.bcp --port 8000
```

Then connect with any OpenAI SDK client (`base_url="http://127.0.0.1:8000/v1"`).
