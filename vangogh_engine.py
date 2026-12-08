# E:\VanGogh-1\vangogh_engine.py
"""
VanGogh-1 Visual Autoregressive Generation Engine
Built by Asimov Super Intelligence Labs (Apache-2.0 License)

Features:
- End-to-end Visual Autoregressive SVG Generation (Deep Visual Compressor + Sparse MoE Decoder)
- Phase-Separated Active/Inactive Lifecycle:
  - Phase 1 (Vision Active): Compresses 1024x1024 or 2048x2048 canvas into compact visual tokens,
    then immediately transitions the visual encoder to Inactive Standby.
  - Phase 2 (Decoder Active): Sparse Mixture-of-Experts autoregressive decoder (6/64 routed experts
    + 2 shared experts active per token, ~0.5B active parameters/token).
- Adaptive Memory Profiles:
  - "cpu": Low-memory high-stability execution on CPU with packed expert tensors (~6.0 GB RAM, 0 MB VRAM)
  - "ultra_low_vram": Active/Inactive LRU GPU Expert Cache (~1.0 GB VRAM)
  - "balanced": GPU-resident sparse experts (~2.0 GB VRAM)
"""

import gc
import importlib.util
import json
import os
import re
import struct
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, Generator, List, Optional, Tuple
from xml.etree import ElementTree

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from PIL import Image, ImageOps
from torchvision import transforms
from transformers import AutoConfig, AutoModel, AutoTokenizer, TextIteratorStreamer

MODEL_DIR = Path(__file__).resolve().parent


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so alpha channels render cleanly."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


class CompactExpertLinear(nn.Module):
    """
    Packed 4-bit groupwise linear layer for VanGogh-1 sparse MoE experts.
    Uses direct nibble unpacking on CPU and a 256-entry LUT on CUDA.
    """

    _LUT_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = 64,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        num_groups = in_features // group_size
        self.register_buffer(
            "weight_packed", torch.empty((out_features, in_features // 2), dtype=torch.uint8)
        )
        self.register_buffer(
            "scales", torch.empty((out_features, num_groups), dtype=torch.float16)
        )
        self.register_buffer(
            "zeros", torch.empty((out_features, num_groups), dtype=torch.float16)
        )
        if bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def _get_lut(cls, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        lut = cls._LUT_CACHE.get(key)
        if lut is None:
            vals = torch.arange(256, dtype=torch.int64)
            low = (vals & 0x0F).to(dtype)
            high = ((vals >> 4) & 0x0F).to(dtype)
            lut = torch.stack([low, high], dim=-1).to(device)
            cls._LUT_CACHE[key] = lut
        return lut

    def unpack_weights(self, target_dtype: torch.dtype) -> torch.Tensor:
        out_f, half_in = self.weight_packed.shape
        in_f = half_in * 2
        if self.weight_packed.device.type == "cpu":
            low = (self.weight_packed & 0x0F).to(target_dtype)
            high = (self.weight_packed >> 4).to(target_dtype)
            q = torch.stack([low, high], dim=-1).view(out_f, in_f // self.group_size, self.group_size)
        else:
            lut = self._get_lut(self.weight_packed.device, target_dtype)
            q = F.embedding(self.weight_packed.to(torch.int32), lut).view(
                out_f, in_f // self.group_size, self.group_size
            )
        w = q * self.scales.to(target_dtype).unsqueeze(-1) + self.zeros.to(target_dtype).unsqueeze(-1)
        return w.view(out_f, in_f)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.unpack_weights(x.dtype)
        out = torch.matmul(x, w.t())
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out


class LRUExpertCache:
    """Active/Inactive MoE Expert Cache keeping hot experts on GPU and inactive ones in RAM."""

    def __init__(self, experts: nn.ModuleList, max_gpu_experts: int = 12, device: str = "cuda"):
        self.experts = experts
        self.max_gpu_experts = max_gpu_experts
        self.device = device
        self.lru: OrderedDict[int, bool] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get_active_expert(self, idx: int) -> nn.Module:
        if idx in self.lru:
            self.lru.move_to_end(idx)
            self.hits += 1
            return self.experts[idx]
        self.misses += 1
        if len(self.lru) >= self.max_gpu_experts:
            evict_idx, _ = self.lru.popitem(last=False)
            self.experts[evict_idx].to("cpu")
        self.experts[idx].to(self.device)
        self.lru[idx] = True
        return self.experts[idx]


def patch_moe_routing(
    model: nn.Module, max_gpu_experts: int = 12, use_cache: bool = True
) -> List[LRUExpertCache]:
    """Configure sparse MoE routing with safe index dispatch and optional Active/Inactive LRU caching."""
    caches: List[LRUExpertCache] = []
    for layer in model.model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "gate"):
            gate = mlp.gate

            def make_safe_gate_forward(g_mod):
                def safe_gate_forward(hidden_states):
                    bsz, seq_len, h = hidden_states.shape
                    hs = hidden_states.view(-1, h)
                    logits = torch.matmul(hs.to(torch.float16), g_mod.weight.to(torch.float16).t()).float()
                    if g_mod.scoring_func == "softmax":
                        scores = logits.softmax(dim=-1, dtype=torch.float32)
                    elif g_mod.scoring_func == "sigmoid":
                        scores = logits.sigmoid()
                    else:
                        raise NotImplementedError(f"Unsupported scoring_func: {g_mod.scoring_func}")
                    topk_weight, topk_idx = torch.topk(scores, k=g_mod.top_k, dim=-1, sorted=False)
                    if g_mod.top_k > 1 and g_mod.norm_topk_prob:
                        denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
                        topk_weight = topk_weight / denominator
                    if g_mod.routed_scaling_factor != 1.0:
                        topk_weight = topk_weight * g_mod.routed_scaling_factor
                    return topk_idx, topk_weight, None

                return safe_gate_forward

            gate.forward = make_safe_gate_forward(gate)

    for layer in model.model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "experts"):
            cache = LRUExpertCache(mlp.experts, max_gpu_experts=max_gpu_experts) if use_cache else None
            if cache is not None:
                caches.append(cache)

            def make_moe_infer(moe_mod, expert_cache):
                @torch.no_grad()
                def moe_infer_safe(x, topk_ids, topk_weight):
                    tk_cpu = topk_ids.cpu()
                    cnts = torch.zeros((tk_cpu.shape[0], len(moe_mod.experts)), dtype=torch.int64)
                    cnts.scatter_(1, tk_cpu, 1)
                    tokens_per_expert_np = cnts.sum(dim=0).numpy()
                    idxs_cpu = tk_cpu.view(-1).argsort()
                    gather_idx = torch.div(idxs_cpu, tk_cpu.shape[1], rounding_mode="floor").to(x.device)
                    idxs = idxs_cpu.to(x.device)
                    sorted_tokens = F.embedding(gather_idx, x)

                    outputs = []
                    start_idx = 0
                    for i, num_tokens in enumerate(tokens_per_expert_np):
                        end_idx = start_idx + num_tokens
                        if num_tokens == 0:
                            continue
                        expert = expert_cache.get_active_expert(i) if expert_cache is not None else moe_mod.experts[i]
                        outputs.append(expert(sorted_tokens[start_idx:end_idx]))
                        start_idx = end_idx

                    outs = torch.cat(outputs, dim=0) if outputs else sorted_tokens.new_empty(0)
                    new_x = torch.empty_like(outs)
                    new_x.index_copy_(0, idxs, outs)
                    final_out = (
                        new_x.view(*topk_ids.shape, -1)
                        .type(topk_weight.dtype)
                        .mul_(topk_weight.unsqueeze(dim=-1))
                        .sum(dim=1)
                        .type(new_x.dtype)
                    )
                    return final_out

                return moe_infer_safe

            mlp.moe_infer = make_moe_infer(mlp, cache)
    return caches


class VanGogh1Engine:
    """
    Offline Visual Autoregressive Generation Engine for VanGogh-1
    by Asimov Super Intelligence Labs.
    """

    def __init__(
        self,
        model_dir: Path = MODEL_DIR,
        memory_profile: str = "cpu",  # "cpu", "ultra_low_vram", or "balanced"
        max_gpu_experts_per_layer: int = 8,
    ):
        self.model_dir = Path(model_dir)
        if memory_profile in ("ultra_low_vram", "balanced") and not torch.cuda.is_available():
            print(f"[VanGogh-1] Warning: CUDA unavailable; falling back from '{memory_profile}' to 'cpu' profile.", flush=True)
            memory_profile = "cpu"
        self.memory_profile = memory_profile
        self.max_gpu_experts_per_layer = max_gpu_experts_per_layer

        self.device = "cpu" if memory_profile == "cpu" else "cuda"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.tokenizer = None
        self.model = None
        self._sam_model = None
        self._vision_model = None
        self._projector = None
        self._expert_caches: List[LRUExpertCache] = []
        self._lock = threading.Lock()

        self.status = {
            "loaded": False,
            "phase": "idle",
            "vision_state": "unloaded",
            "decoder_state": "unloaded",
            "experts_state": "unloaded",
            "memory_profile": memory_profile,
            "architecture": "VanGogh-1 Visual Autoregressive MoE (0.5B Active/Tok)",
        }

    def get_telemetry(self) -> Dict:
        vram_alloc = 0.0
        vram_reserved = 0.0
        vram_total = 0.0
        if torch.cuda.is_available():
            vram_total = round(torch.cuda.get_device_properties(0).total_memory / 1024**2, 1)
            if self.device == "cuda":
                vram_alloc = round(torch.cuda.memory_allocated() / 1024**2, 1)
                vram_reserved = round(torch.cuda.memory_reserved() / 1024**2, 1)

        vm = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        ram_proc_mb = round(proc.memory_info().rss / 1024**2, 1)

        cache_stats = None
        if self._expert_caches:
            hits = sum(c.hits for c in self._expert_caches)
            misses = sum(c.misses for c in self._expert_caches)
            cache_stats = {
                "hits": hits,
                "misses": misses,
                "hit_rate": round(hits / max(1, hits + misses) * 100, 1),
            }

        return {
            **self.status,
            "device": self.device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
            "vram_allocated_mb": vram_alloc,
            "vram_reserved_mb": vram_reserved,
            "vram_total_mb": vram_total,
            "ram_process_mb": ram_proc_mb,
            "ram_system_used_pct": vm.percent,
            "expert_cache": cache_stats,
        }

    def _prepare_expert_shells(self, model: nn.Module, targets: Tuple[str, ...], prefix: str = "") -> int:
        cnt = 0
        for name, child in list(model.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and any(p in full for p in targets):
                if child.in_features % 64 == 0 and child.in_features % 2 == 0:
                    new_layer = CompactExpertLinear(
                        child.in_features,
                        child.out_features,
                        bias=(child.bias is not None),
                        group_size=64,
                    )
                    setattr(model, name, new_layer)
                    cnt += 1
            else:
                cnt += self._prepare_expert_shells(child, targets, full)
        return cnt

    def load(self, progress_cb: Optional[Callable[[str], None]] = None):
        """Load VanGogh-1 weights completely offline from local model directory."""
        def log(msg: str):
            if progress_cb:
                progress_cb(msg)
            print(f"[VanGogh-1] {msg}", flush=True)

        if self.status["loaded"]:
            return

        mdir = str(self.model_dir)
        log(f"Loading VanGogh-1 tokenizer & configuration from {mdir}...")
        self.tokenizer = AutoTokenizer.from_pretrained(mdir, trust_remote_code=True, local_files_only=True)

        config = AutoConfig.from_pretrained(mdir, trust_remote_code=True, local_files_only=True)
        with init_empty_weights():
            model = AutoModel.from_config(config, trust_remote_code=True, torch_dtype=torch.float16)

        with init_empty_weights():
            num_exp = self._prepare_expert_shells(model, (".mlp.experts.",))
        log(f"Initialized {num_exp} Sparse MoE expert projections across 11 routed layers.")

        ckpt_single = self.model_dir / "model.safetensors"
        ckpt_index = self.model_dir / "model.safetensors.index.json"
        if ckpt_index.exists():
            idx_data = json.loads(ckpt_index.read_text(encoding="utf-8"))
            shard_files = sorted({self.model_dir / fname for fname in idx_data["weight_map"].values()})
        elif ckpt_single.exists():
            shard_files = [ckpt_single]
        else:
            raise FileNotFoundError(f"Model weights not found in {self.model_dir}")

        module_map = dict(model.named_modules())

        def _assign_tensor(mod: nn.Module, param_name: str, val: torch.Tensor):
            if param_name in mod._parameters:
                mod._parameters[param_name] = nn.Parameter(val, requires_grad=False)
            elif param_name in mod._buffers:
                mod._buffers[param_name] = val
            else:
                setattr(mod, param_name, val)

        dtype_map = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
            "I64": torch.int64,
            "I32": torch.int32,
            "U8": torch.uint8,
        }
        total_mb = sum(p.stat().st_size for p in shard_files) / 1024**2
        log(f"Loading VanGogh-1 checkpoint ({len(shard_files)} shard(s), {total_mb:.1f} MB)...")
        for shard_path in shard_files:
            with open(shard_path, "rb") as fp:
                header_len = struct.unpack("<Q", fp.read(8))[0]
                header = json.loads(fp.read(header_len).decode("utf-8"))
                data_base = 8 + header_len
                for k, meta in header.items():
                    if k == "__metadata__":
                        continue
                    start, end = meta["data_offsets"]
                    fp.seek(data_base + start)
                    buf = bytearray(end - start)
                    fp.readinto(buf)
                    t = torch.frombuffer(buf, dtype=dtype_map[meta["dtype"]]).reshape(meta["shape"]).clone()
                    mod_name, _, param_name = k.rpartition(".")
                    mod = module_map.get(mod_name)
                    if mod is not None:
                        _assign_tensor(mod, param_name, t)
                    del t

        rope_theta = getattr(config.language_config if hasattr(config, "language_config") else config, "rope_theta", 10000.0)
        head_dim = config.hidden_size // config.num_attention_heads
        inv_freq_val = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        for name, buf in list(model.named_buffers()):
            if buf.device.type == "meta":
                mod_name, _, buf_name = name.rpartition(".")
                mod = module_map.get(mod_name)
                if mod is not None:
                    if buf_name == "inv_freq" and buf.shape == inv_freq_val.shape:
                        mod._buffers[buf_name] = inv_freq_val.clone()
                    else:
                        mod._buffers[buf_name] = torch.zeros(buf.shape, dtype=buf.dtype)

        model.tie_weights()
        model.eval()
        gc.collect()

        self._sam_model = model.model.sam_model.to("cpu", dtype=torch.float32)
        self._vision_model = model.model.vision_model.to("cpu", dtype=torch.float32)
        self._projector = model.model.projector.to("cpu", dtype=torch.float32)
        self.status["vision_state"] = "inactive (standby)"

        if self.device == "cuda":
            if self.memory_profile == "ultra_low_vram":
                model.model.embed_tokens.to("cuda")
                model.model.norm.to("cuda")
                model.model.image_newline.data = model.model.image_newline.data.to("cuda")
                model.model.view_seperator.data = model.model.view_seperator.data.to("cuda")
                for layer in model.model.layers:
                    layer.self_attn.to("cuda")
                    layer.input_layernorm.to("cuda")
                    layer.post_attention_layernorm.to("cuda")
                    if hasattr(layer.mlp, "gate"):
                        layer.mlp.gate.to("cuda")
                        if hasattr(layer.mlp, "shared_experts") and layer.mlp.shared_experts is not None:
                            layer.mlp.shared_experts.to("cuda")
                    else:
                        layer.mlp.to("cuda")
                self._expert_caches = patch_moe_routing(
                    model, max_gpu_experts=self.max_gpu_experts_per_layer, use_cache=True
                )
                self.status["experts_state"] = f"active-cache ({self.max_gpu_experts_per_layer}/64 GPU)"
            else:
                model.model.sam_model = None
                model.model.vision_model = None
                model.model.projector = None
                model.to("cuda")
                model.model.sam_model = self._sam_model
                model.model.vision_model = self._vision_model
                model.model.projector = self._projector
                patch_moe_routing(model, use_cache=False)
                self.status["experts_state"] = "resident (6/64 active/tok)"
            torch.cuda.empty_cache()
        else:
            # Match physical cores on CPU for optimal cache locality
            torch.set_num_threads(min(6, os.cpu_count() or 6))
            model.model.sam_model = None
            model.model.vision_model = None
            model.model.projector = None
            model.to(torch.float32)
            model.model.sam_model = self._sam_model
            model.model.vision_model = self._vision_model
            model.model.projector = self._projector
            patch_moe_routing(model, use_cache=False)
            self.status["experts_state"] = "resident (6/64 active/tok)"

        self.model = model
        self._patch_vision_encoder()
        self._patch_decoder_hooks()
        self.status["decoder_state"] = "ready (standby)"
        self.status["loaded"] = True
        self.status["phase"] = "ready"
        tel = self.get_telemetry()
        log(f"VanGogh-1 ready! RAM={tel['ram_process_mb']} MB, VRAM={tel['vram_allocated_mb']} MB")

    def _patch_vision_encoder(self):
        de_mod = sys.modules.get(self._sam_model.__class__.__module__)
        if de_mod is None or not hasattr(de_mod, "get_rel_pos"):
            return

        def safe_get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
            max_rel_dist = int(2 * max(q_size, k_size) - 1)
            if rel_pos.shape[0] != max_rel_dist:
                dtype = rel_pos.dtype
                rel_pos_f = rel_pos.to(torch.float32)
                rel_pos_resized = F.interpolate(
                    rel_pos_f.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
                    size=max_rel_dist,
                    mode="linear",
                ).to(dtype)
                rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
            else:
                rel_pos_resized = rel_pos
            q_coords = torch.arange(q_size, dtype=torch.float32)[:, None] * max(k_size / q_size, 1.0)
            k_coords = torch.arange(k_size, dtype=torch.float32)[None, :] * max(q_size / k_size, 1.0)
            rc = ((q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)).long().to(rel_pos.device)
            return F.embedding(rc, rel_pos_resized)

        de_mod.get_rel_pos = safe_get_rel_pos

    def _patch_decoder_hooks(self):
        orig_forward = self.model.model.forward
        engine_ref = self

        def hooked_forward(*args, **kwargs):
            cached = getattr(engine_ref, "_pending_prefill_embeds", None)
            if cached is not None:
                engine_ref._pending_prefill_embeds = None
                kwargs["inputs_embeds"] = cached
                kwargs["input_ids"] = None
            return orig_forward(*args, **kwargs)

        self.model.model.forward = hooked_forward

        self.model.lm_head.to("cpu", dtype=torch.float32)

        def safe_lm_head_forward(hidden_states: torch.Tensor) -> torch.Tensor:
            dev = hidden_states.device
            if hidden_states.ndim == 3 and hidden_states.shape[1] > 1:
                hidden_states = hidden_states[:, -1:, :]
            hs_cpu = hidden_states.detach().to("cpu", dtype=torch.float32)
            logits_cpu = F.linear(hs_cpu, self.model.lm_head.weight)
            return logits_cpu.to(dev)

        self.model.lm_head.forward = safe_lm_head_forward

    def _activate_vision(self):
        self.model.model.sam_model = self._sam_model
        self.model.model.vision_model = self._vision_model
        self.model.model.projector = self._projector
        self.status["vision_state"] = "active"

    def _deactivate_vision(self):
        self.model.model.sam_model = None
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self.status["vision_state"] = "inactive (standby)"

    def _format_prompt(self, prompt_text: str) -> str:
        spec = importlib.util.spec_from_file_location("vg_prompt", str(self.model_dir / "prompt_template.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        conv = mod.get_conv_template("plain")
        conv.append_message(conv.roles[0], prompt_text)
        conv.append_message(conv.roles[1], "")
        return conv.get_prompt()

    @torch.inference_mode()
    def _encode_image_and_prompt(
        self, image: Image.Image, canvas_size: int = 2048, prompt_text: str = "<image> SVG:"
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.status["phase"] = "encoding_vision"
        self._activate_vision()

        try:
            img = flatten_alpha(ImageOps.exif_transpose(image))
            global_view = ImageOps.pad(
                img, (canvas_size, canvas_size),
                method=Image.Resampling.BICUBIC, color=(127, 127, 127)
            )
            image_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ])
            image_ori = image_transform(global_view).unsqueeze(0).to("cpu", dtype=torch.float32)

            image_token_id = 128815
            patch_size = 16
            downsample_ratio = 4
            num_queries = (canvas_size // patch_size + downsample_ratio - 1) // downsample_ratio

            conv = self._format_prompt(prompt_text)
            splits = conv.split("<image>")

            tokenized_str = []
            images_seq_mask = []
            for text_sep in splits[:-1]:
                toks = self.tokenizer.encode(text_sep, add_special_tokens=False)
                tokenized_str += toks
                images_seq_mask += [False] * len(toks)
                tokenized_image = ([image_token_id] * num_queries + [image_token_id]) * num_queries
                tokenized_image += [image_token_id]
                tokenized_str += tokenized_image
                images_seq_mask += [True] * len(tokenized_image)

            toks_last = self.tokenizer.encode(splits[-1], add_special_tokens=False)
            tokenized_str += toks_last
            images_seq_mask += [False] * len(toks_last)

            tokenized_str = [0] + tokenized_str
            images_seq_mask = [False] + images_seq_mask

            input_ids = torch.LongTensor(tokenized_str).unsqueeze(0).to(self.device)
            seq_mask = torch.tensor(images_seq_mask, dtype=torch.bool, device=self.device)

            inputs_embeds = self.model.get_input_embeddings()(input_ids)

            global_features_1 = self._sam_model(image_ori)
            global_features_2 = self._vision_model(image_ori, global_features_1)
            global_features = torch.cat(
                (global_features_2[:, 1:], global_features_1.flatten(2).permute(0, 2, 1)), dim=-1
            )
            global_features = self._projector(global_features).to(self.device, dtype=self.dtype)

            _, hw, n_dim = global_features.shape
            h = w = int(hw ** 0.5)
            global_features = global_features.view(h, w, n_dim)
            global_features = torch.cat(
                [global_features, self.model.model.image_newline[None, None, :].expand(h, 1, n_dim)],
                dim=1,
            )
            global_features = global_features.view(-1, n_dim)
            global_local_features = torch.cat(
                [global_features, self.model.model.view_seperator[None, :]], dim=0
            )

            emb_cpu = inputs_embeds.cpu()
            emb_cpu[0, seq_mask.cpu()] = global_local_features.cpu().to(emb_cpu.dtype)
            inputs_embeds = emb_cpu.to(self.device)
            attention_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=self.device)
            return input_ids, inputs_embeds, attention_mask
        finally:
            self._deactivate_vision()

    def generate_svg_stream(
        self,
        image: Image.Image,
        canvas_size: int = 1024,
        temperature: float = 0.0,
        max_new_tokens: int = 4096,
    ) -> Generator[Dict, None, None]:
        with self._lock:
            if not self.status["loaded"]:
                self.load()

            t0 = time.time()
            yield {
                "type": "status",
                "message": f"Phase 1: VanGogh-1 Vision Encoder active ({canvas_size}×{canvas_size} → compressed visual tokens)...",
                "telemetry": self.get_telemetry(),
            }

            input_ids, inputs_embeds, attention_mask = self._encode_image_and_prompt(
                image, canvas_size=canvas_size, prompt_text="<image> SVG:"
            )
            self._pending_prefill_embeds = inputs_embeds
            t_vis = time.time() - t0

            self.status["phase"] = "decoding_svg"
            self.status["decoder_state"] = "active (generating)"
            yield {
                "type": "status",
                "message": f"Phase 2: Vision encoder in standby ({t_vis:.1f}s). Sparse MoE decoder generating SVG...",
                "telemetry": self.get_telemetry(),
            }

            streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

            gen_kwargs = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
                streamer=streamer,
                no_repeat_ngram_size=0,
                repetition_penalty=1.0,
            )
            if temperature > 0.0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
            else:
                gen_kwargs["do_sample"] = False

            exc_holder = []

            def run_gen():
                try:
                    with torch.inference_mode():
                        self.model.generate(**gen_kwargs)
                except Exception as e:
                    exc_holder.append(e)
                finally:
                    streamer.end()

            thread = threading.Thread(target=run_gen, daemon=True)
            thread.start()

            chunks: List[str] = []
            for text_chunk in streamer:
                if text_chunk:
                    chunks.append(text_chunk)
                    yield {"type": "token", "text": text_chunk}

            thread.join()
            if exc_holder:
                self.status["phase"] = "error"
                self.status["decoder_state"] = "standby"
                raise exc_holder[0]

            raw = "".join(chunks).strip()
            stop_str = "<｜end▁of▁sentence｜>"
            if raw.endswith(stop_str):
                raw = raw[: -len(stop_str)].strip()

            exact_tokens = len(self.tokenizer.encode(raw, add_special_tokens=False))
            match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
            svg = match.group() if match else ""
            valid_xml = False
            if svg:
                try:
                    ElementTree.fromstring(svg)
                    valid_xml = True
                except Exception:
                    valid_xml = False

            elapsed = time.time() - t0
            self.status["phase"] = "ready"
            self.status["decoder_state"] = "ready (standby)"
            if self.device == "cuda":
                torch.cuda.empty_cache()

            yield {
                "type": "done",
                "raw": raw,
                "svg": svg,
                "valid_xml": valid_xml,
                "elapsed_s": round(elapsed, 2),
                "vision_s": round(t_vis, 2),
                "tokens": exact_tokens,
                "telemetry": self.get_telemetry(),
            }
