# VanGogh-1 Benchmark Report

[← Back to Model Card](README.md)

| Property | Value |
|---|---|
| **Organization** | Asimov Super Intelligence Labs |
| **Model** | `VanGogh-1` (3.34B total / ~0.5B active parameters per token) |
| **Checkpoint** | `model.safetensors` (`3,043.3 MB` on disk) |
| **License** | Apache-2.0 |

---

## 1. Test Environment

| Component | Specification |
|---|---|
| **CPU** | AMD Ryzen 5 5500 (6 Cores / 12 Threads) |
| **System RAM** | 16 GB DDR4 (15.87 GiB usable) |
| **GPU** | NVIDIA GeForce RTX 3050 (6 GB VRAM, WDDM) |
| **OS & Runtime** | Windows (Python 3.11.15, PyTorch 2.14.1, Transformers 4.46.3) |

---

## 2. End-to-End Generation Benchmark (`examples/geometric_badge.png`)

**Reproducibility Command:**

```bash
python infer.py examples/geometric_badge.png examples/geometric_badge.svg --canvas 1024 --temp 0.0 --max-tokens 1024 --profile cpu
```

| Metric | Measured Result |
|---|---:|
| **Checkpoint Load Time** | `22.06 s` |
| **Phase 1 — Visual Encoding (`1024×1024`)** | `12.71 s` |
| **Phase 2 — Autoregressive SVG Decode** | `257.56 s` |
| **Total Generation Time (excl. load)** | `270.27 s` |
| **Total End-to-End Time (incl. load)** | `292.33 s` |
| **Generated Tokens** | `313` tokens |
| **Decode Throughput** | `1.22 tok/s` |
| **Process RAM (Load → End)** | `6,382.6 MB` → `5,727.4 MB` |
| **GPU VRAM Usage** | `0.0 MB` |
| **XML Well-Formedness (`xml.etree.ElementTree`)** | **Pass (`1/1`)** |

### Semantic Structure Inspection (`examples/geometric_badge.svg`)

The generated SVG decomposed the input raster into 4 `<g>` layers matching the input regions and palette:
- `<g id="background">`: `#f6f7fc` canvas path
- `<g id="rounded-frame">`: `#6c63ff` outer border + `#181824` rounded inner frame
- `<g id="circle">`: `#32bff3` Bezier circle path
- `<g id="triangle">`: `#f176c5` closed polygon path

---

## 3. Adaptive Memory Profile Comparison

Measured at model load (`1024×1024` target configuration) on the test environment above:

| Profile | Resident VRAM (Load) | Process RAM (Load) | Active/Inactive Strategy |
|---|---:|---:|---|
| **`cpu` (Default)** | `0.0 MB` | `~5.7–6.4 GB` | Vision & Sparse MoE Decoder on CPU; 6 physical threads |
| **`ultra_low_vram`** | `982.7 MB` | `~3.8–4.0 GB` | Vision on CPU; 8/64 LRU GPU Expert Cache per layer |
| **`balanced`** | `1,966.1–2,282.1 MB` | `~2.5–2.9 GB` | Vision on CPU; all 704 Sparse MoE experts GPU-resident |

> **Hardware Note:** On the test system (6 GB VRAM, Windows WDDM, NVIDIA Driver 610.62), the `cpu` profile avoids CUDA/cuBLAS driver faults and completed end-to-end generation (`313` tokens, valid XML). Use `ultra_low_vram` or `balanced` only on CUDA environments without WDDM memory contention.

---

## 4. Storage & Footprint Efficiency

| Artifact | Size |
|---|---:|
| `model-00001/2-of-00002.safetensors` + index | `3,043.3 MB` |
| `tokenizer.json` + configs | `10.6 MB` |
| Inference & Docs (`vangogh_engine.py`, `infer.py`, `README.md`, `BENCHMARKS.md`, `examples/`) | `< 0.5 MB` |
| **Total Repository Footprint** | **~3.05 GB** |
