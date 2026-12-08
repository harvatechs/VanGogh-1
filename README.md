<div align="center">

# VanGogh-1

<p><strong>Open-Weight Visual Autoregressive Vector Generation Model</strong></p>
<p><em>Built by Asimov Super Intelligence Labs</em></p>

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2563eb.svg)](LICENSE)
[![Hugging Face: harvadeeplabs/VanGogh-1](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-harvadeeplabs%2FVanGogh--1-ffc107.svg)](https://huggingface.co/harvadeeplabs/VanGogh-1)
[![GitHub: harvatechs/VanGogh-1](https://img.shields.io/badge/GitHub-harvatechs%2FVanGogh--1-181717.svg?logo=github)](https://github.com/harvatechs/VanGogh-1)
[![Parameters: 3.34B Total | ~0.5B Active](https://img.shields.io/badge/Parameters-3.34B%20Total%20%7C%20~0.5B%20Active-6c63ff.svg)](#architecture)
[![Context Length: 32,768](https://img.shields.io/badge/Context-32%2C768%20Tokens-0ea5e9.svg)](#architecture)
[![Weights: 3.04 GB](https://img.shields.io/badge/Weights-3.04%20GB%20Safetensors-10b981.svg)](#repository-structure)

<br/>

<img src="assets/main-banner-gif.gif" alt="VanGogh-1 Hero Banner" width="100%"/>

<br/><br/>

<img src="assets/VanGogh-1-Live-SVG-Demo.gif" alt="VanGogh-1 Live SVG Generation Demo" width="100%"/>
<p><em>Live SVG Painting &amp; Streaming XML Demo — <a href="https://harvatechs.github.io/VanGogh-1/">Interactive Project Page</a></em></p>

</div>

---

## Release Highlights

- **[2026-12-08]** Released **VanGogh-1** open-weight checkpoint (`model-00001-of-00002.safetensors` + `model-00002-of-00002.safetensors`, `3,043.3 MB`), architecture definitions, and offline inference engine under the **Apache License 2.0** by **Asimov Super Intelligence Labs**.
- **Available Everywhere:** Mirror-hosted on [Hugging Face Hub (`harvadeeplabs/VanGogh-1`)](https://huggingface.co/harvadeeplabs/VanGogh-1) and [GitHub (`harvatechs/VanGogh-1`)](https://github.com/harvatechs/VanGogh-1).
- **~0.5B Active Parameters per Token:** Combines a 3.34B-parameter Sparse Mixture-of-Experts (`VanGogh1DecoderModel`) with dual-stream visual compression (`sam_model` + `vision_model` + `MlpProjector`).
- **Consumer-Hardware Ready:** Runs end-to-end on CPU (`0.0 MB` VRAM, `~5.7–6.4 GB` RAM) or GPU (`~982.7 MB`–`2.28 GB` VRAM) via phase-separated Active/Inactive lifecycle management.

---

## Overview

Generating complete Scalable Vector Graphics (`<svg>`) for complex images frequently requires thousands of output tokens, creating a long-context bottleneck for dense vision-language models. **VanGogh-1** addresses this bottleneck from both ends:

1. **Dual-Stream Visual Compression (`sam_model` + `vision_model` + `MlpProjector`):** Resizes and pads input raster images (`PNG`, `JPG`, `WebP`) onto a `1024×1024` or `2048×2048` neutral gray canvas without tiling, compressing the visual prefix into **273** or **1,057** compact visual tokens that encode stroke geometry, spatial layout, and color values.
2. **Sparse Mixture-of-Experts Decoder (`VanGogh1DecoderModel`):** A 12-layer, **2.93B-parameter** autoregressive Transformer (within a **3.34B-parameter** end-to-end model) that activates only **6 of 64 routed experts + 2 shared experts (~0.5B parameters)** per token across a **32,768-token** context window.
3. **Phase-Separated Active/Inactive Lifecycle:** During Phase 1, the visual encoder activates in CPU RAM to compute visual embeddings; immediately after encoding, it detaches to **Inactive Standby** (`sam_model=None` in the forward pass) so Phase 2 decoding executes with minimal memory overhead.

---

## Architecture

```mermaid
flowchart LR
    A["Input Raster Image\n(PNG / JPG / WebP)"] --> B["Alpha Flatten + Aspect Pad\n(1024x1024 or 2048x2048)"]
    B --> C["Dual-Stream Vision Encoder\n(sam_model + vision_model + MlpProjector)"]
    C --> D["273 or 1,057 Visual Tokens\n(Vision -> Inactive Standby)"]
    D --> E["VanGogh1DecoderModel\n(Layer 0 Dense + 11 Sparse MoE Layers)"]
    E --> F["Structured Semantic SVG\n(svg / g / path XML)"]
```

### Parameter Breakdown

| Subsystem | Configuration | Parameters | Active / Token |
|---|---|---:|:---:|
| **Visual Encoder — Local Stream** | `sam_model`: 12L ViT (`768` dim, 12 heads, windowed + global attn) | 95.57M | Phase 1 only |
| **Visual Encoder — Global Stream** | `vision_model`: 24L ViT (`1024` dim, 16 heads) | 303.18M | Phase 1 only |
| **Visual Projector** | `MlpProjector`: Linear (`2048 → 1280`) | 2.62M | Phase 1 only |
| **Token Embeddings & LM Head** | `embed_tokens` + `lm_head` (`129,280` vocab, `1280` dim) | 330.96M | Lookup + Output |
| **Decoder Attention** | 12L MHA (`10` heads, `128` head dim, RoPE, `32,768` ctx) | 78.64M | 78.64M |
| **Layer 0 Dense FFN** | SwiGLU (`1280 → 6848 → 1280`) | 26.30M | 26.30M |
| **MoE Shared Experts** | 11 layers × 2 shared experts (`1792` intermediate) | 75.69M | 75.69M |
| **MoE Routed Experts** | 11 layers × 64 routed experts (`896` intermediate, top-6) | 2,422.21M | ~227.08M |
| **MoE Gates & LayerNorms** | 11 router gates (`0.90M`) + RMSNorms (`0.03M`) | 0.93M | 0.93M |
| **Total** | **End-to-End Visual Autoregressive MoE (`VanGogh1ForCausalLM`)** | **3,336.11M** | **~0.5B** |

---

## Repository Structure

```text
VanGogh-1/
├── LICENSE                    # Apache-2.0 License (Asimov Super Intelligence Labs)
├── README.md                  # Model card, architecture, and inference guide
├── BENCHMARKS.md              # Verified hardware & quality benchmark report
├── config.json                # Model configuration (VanGogh1ForCausalLM)
├── configuration.json         # Framework metadata (PyTorch image-text-to-text)
├── configuration_vangogh1.py  # Decoder configuration class (VanGogh1DecoderConfig)
├── modeling_vangogh1.py       # Top-level VanGogh-1 multimodal model
├── vangogh1_decoder.py        # Sparse MoE autoregressive decoder (VanGogh1DecoderModel)
├── vision_encoder.py          # Dual-stream visual compressor
├── prompt_template.py         # Prompt formatting utilities
├── model-00001-of-00002.safetensors # Open-weight shard 1/2 (1,521.6 MB)
├── model-00002-of-00002.safetensors # Open-weight shard 2/2 (1,521.7 MB)
├── model.safetensors.index.json     # Safetensors shard index (6,934 tensors)
├── tokenizer.json             # Tokenizer vocabulary & merges
├── tokenizer_config.json      # Tokenizer configuration
├── special_tokens_map.json    # Special tokens
├── processor_config.json      # Image processor configuration
├── vangogh_engine.py          # Standalone offline inference & lifecycle engine
├── infer.py                   # CLI inference entrypoint
├── requirements.txt           # Python dependencies
├── assets/                    # Branded logos, hero banner, GIF & MP4 showcase
└── examples/                  # Verified input & generated SVG output
```

---

## Inference & Usage

### 1. Prerequisites & Installation

Requires **Python 3.10+** (tested on 3.11.15) and **Git LFS** (`git lfs install`) when cloning the repository so the `3,043.3 MB` sharded checkpoint (`model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors`) downloads completely. For GPU profiles (`ultra_low_vram` or `balanced`), install a CUDA-enabled PyTorch build matching your NVIDIA driver.

```bash
cd VanGogh-1
pip install -r requirements.txt
```

### 2. Command-Line Inference (`infer.py`)

```bash
python infer.py examples/geometric_badge.png output.svg --canvas 1024 --temp 0.0 --max-tokens 4096 --profile cpu
```

**CLI Arguments:**
- `input_image`: Path to input raster image (`PNG`, `JPG`, `WebP`).
- `output_svg` *(optional, default `output.svg`)*: Destination SVG file path.
- `--canvas` (`1024` or `2048`, default `1024`): Input canvas resolution (`273` vs `1,057` visual tokens).
- `--temp` (default `0.0`): Sampling temperature (`0.0` greedy deterministic).
- `--max-tokens` (default `4096`): Maximum generated output tokens.
- `--profile` (`cpu`, `ultra_low_vram`, `balanced`, default `cpu`): Execution memory profile.

### 3. Python API (`VanGogh1Engine`)

> **Recommended:** Use `VanGogh1Engine` (`vangogh_engine.py`) for local inference with this `3,043.3 MB` open-weight checkpoint. It manages the packed sparse expert projections, phase-separated vision lifecycle, and CPU/GPU memory profiles directly.

```python
from PIL import Image
from vangogh_engine import VanGogh1Engine

engine = VanGogh1Engine(
    memory_profile="cpu",          # "cpu", "ultra_low_vram", or "balanced"
    max_gpu_experts_per_layer=8,   # Used by "ultra_low_vram" LRU expert cache
)
engine.load()

with Image.open("examples/geometric_badge.png") as img:
    for event in engine.generate_svg_stream(
        img,
        canvas_size=1024,          # 1024 (fast) or 2048 (high detail)
        temperature=0.0,           # 0.0 deterministic; 0.5-0.8 for photos/art
        max_new_tokens=4096,
    ):
        if event["type"] == "status":
            print(event["message"])
        elif event["type"] == "token":
            print(event["text"], end="", flush=True)
        elif event["type"] == "done":
            # Fall back to event["raw"] if generation stopped before </svg>
            svg_out = event["svg"] or event["raw"]
            with open("output.svg", "w", encoding="utf-8") as f:
                f.write(svg_out)
            print(f"\nValid XML: {event['valid_xml']} | Tokens: {event['tokens']}")
```

### 4. Inspecting Configuration with `transformers`

The repository is compatible with Hugging Face `AutoConfig` and `AutoTokenizer` (`trust_remote_code=True`):

```python
from transformers import AutoConfig, AutoTokenizer

config = AutoConfig.from_pretrained(".", trust_remote_code=True, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(".", trust_remote_code=True, local_files_only=True)
print(type(config).__name__, config.model_type, len(tokenizer))
```

> **Note:** Because `model.safetensors` stores packed 4-bit sparse expert tensors (`CompactExpertLinear`) for a compact `3.04 GB` footprint, use `VanGogh1Engine` or `infer.py` rather than raw `AutoModel.from_pretrained(...)` to load and run weights.

---

## Inference Tuning & Memory Profiles

### Sampling Temperature

| Image Domain | Recommended Temperature | Behavior |
|---|:---:|---|
| **Logos, UI, CAD, Diagrams, Charts** | `0.0 – 0.3` | Deterministic sampling; reduces coordinate and color variance |
| **Illustrations & Natural Photos** | `0.5 – 0.8` | Avoids repetitive loops and encourages higher stroke variation |

### Canvas Resolution

- **`1024×1024` (273 visual tokens):** Faster encoding and prefill; well suited for icons, badges, logos, and clean geometric layouts.
- **`2048×2048` (1,057 visual tokens):** Preserves fine strokes, dense diagrams, and small text details. Transparent pixels are automatically composited onto white before padding onto a neutral gray `(127, 127, 127)` canvas.

### Adaptive Memory Profiles

| Profile | VRAM Footprint | Process RAM | Description |
|---|---:|---:|---|
| `cpu` *(default)* | `0.0 MB` | `~5.7–6.4 GB` | CPU-only execution using 6 physical threads; requires 0 MB VRAM |
| `ultra_low_vram` | `~982.7 MB` | `~3.8–4.0 GB` | Active/Inactive LRU GPU Expert Cache (8/64 experts/layer on GPU) |
| `balanced` | `~1.97–2.28 GB` | `~2.5–2.9 GB` | All 704 Sparse MoE experts GPU-resident; `lm_head` on CPU |

If `ultra_low_vram` or `balanced` is selected without CUDA available, `VanGogh1Engine` logs a warning and falls back to `cpu`. On Windows WDDM systems with 6 GB VRAM and NVIDIA Driver 610.62, use the `cpu` profile to avoid CUDA/cuBLAS driver contention.

---

## Benchmark Summary

Measured end-to-end on a consumer desktop (**AMD Ryzen 5 5500**, 16 GB RAM, `cpu` profile, `1024×1024` canvas, `examples/geometric_badge.png`):

- **Checkpoint Load Time:** `22.06 s`
- **Phase 1 — Visual Encoding:** `12.71 s` (Visual Encoder → Inactive Standby)
- **Phase 2 — Autoregressive SVG Decode:** `257.56 s` for `313` tokens (`1.22 tok/s`)
- **Output Validity:** Valid XML on the tested sample (`1/1`, verified via `xml.etree.ElementTree.fromstring`)
- **Memory Footprint:** `5,727.4 MB` RAM, `0.0 MB` VRAM

Full hardware telemetry, profile comparisons, and generated SVG inspection are documented in [BENCHMARKS.md](BENCHMARKS.md).

---

## Training & Release Scope

This release provides the **open-weight inference checkpoint** (`model.safetensors`, `3,043.3 MB`), model architecture definitions, and offline inference engine under the Apache-2.0 License. Training scripts and pre-training datasets are not included in this repository.

## Limitations & Intended Use

- **Complex Photographic Scenes:** High-detail photographs may require `2048×2048` canvas resolution and `--max-tokens 8192` or higher to capture fine textures.
- **Text Rendering:** Small or stylized text inside raster images is approximated as vector paths or `<text>` elements depending on contrast and resolution.
- **Out-of-Scope Use:** Not intended for automated generation of deceptive documents or security-critical vector assets without human verification.

---

## License & Citation

**VanGogh-1** is released by **Asimov Super Intelligence Labs** under the [Apache License 2.0](LICENSE).

```bibtex
@misc{asimov_vangogh1_2026,
  title  = {VanGogh-1: Open-Weight Visual Autoregressive Vector Generation Model},
  author = {Asimov Super Intelligence Labs},
  year   = {2026}
}
```
