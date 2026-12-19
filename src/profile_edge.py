"""
Edge Deployment Profiling for MedPhishGuard (Table VIII).

Exports the trained seed-42 MedPhishGuard model to ONNX (FP32 and INT8 dynamic quantized)
and benchmarks:
  - Model size (MB)
  - Peak RAM (MB)
  - Model inference latency (ms)
  - End-to-end latency (ms) (preprocessing + tokenization + image transform + inference)
  - CPU utilization (%)
  - Energy per inference (J) (estimated from measured latency x platform power envelope)
"""

import json
import os
import platform
import time
from pathlib import Path
from typing import Dict

import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from transformers import AutoTokenizer

from features import IMAGE_TRANSFORM, META_COLS, MetadataPreprocessor
from models import MedPhishGuard


CKPT_DIR = Path("checkpoints")
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
MODEL_NAME = "checkpoints/tinybert_local"


class MedPhishOnnxWrapper(torch.nn.Module):
    def __init__(self, model: MedPhishGuard):
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        image: torch.Tensor,
        meta: torch.Tensor,
    ):
        logits, alphas = self.model(input_ids, attention_mask, image, meta, modality_mask=None)
        return torch.sigmoid(logits), alphas


def benchmark_onnx(
    onnx_path: Path,
    num_threads: int,
    sample_row: pd.Series,
    tokenizer,
    meta_prep: MetadataPreprocessor,
    power_watts: float,
    n_runs: int = 40,
) -> Dict:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    proc = psutil.Process(os.getpid())
    ram_before = proc.memory_info().rss / (1024 ** 2)

    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Prepare single sample inputs
    combined_text = f"URL: {sample_row['url']} [SEP] Text: {sample_row['notification_text']}"
    img_path = DATA_DIR / sample_row["screenshot_path"]
    sample_df = pd.DataFrame([sample_row])

    # Warmup
    for _ in range(8):
        enc = tokenizer([combined_text], padding="max_length", truncation=True, max_length=64, return_tensors="np")
        img = Image.open(img_path).convert("RGB")
        img_np = IMAGE_TRANSFORM(img).unsqueeze(0).numpy().astype(np.float32)
        meta_np = meta_prep.transform(sample_df).astype(np.float32)
        session.run(None, {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
            "image": img_np,
            "meta": meta_np,
        })

    model_latencies = []
    e2e_latencies = []
    peak_ram_mb = ram_before

    proc.cpu_percent(interval=None)
    t_wall_start = time.perf_counter()

    for _ in range(n_runs):
        t0 = time.perf_counter()
        enc = tokenizer([combined_text], padding="max_length", truncation=True, max_length=64, return_tensors="np")
        img = Image.open(img_path).convert("RGB")
        img_np = IMAGE_TRANSFORM(img).unsqueeze(0).numpy().astype(np.float32)
        meta_np = meta_prep.transform(sample_df).astype(np.float32)
        feed = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
            "image": img_np,
            "meta": meta_np,
        }
        t_inf0 = time.perf_counter()
        session.run(None, feed)
        t_inf1 = time.perf_counter()

        model_latencies.append((t_inf1 - t_inf0) * 1000.0)
        e2e_latencies.append((t_inf1 - t0) * 1000.0)
        rss = proc.memory_info().rss / (1024 ** 2)
        if rss > peak_ram_mb:
            peak_ram_mb = rss

    cpu_pct = proc.cpu_percent(interval=None)
    # Normalize process CPU % by logical CPUs
    n_logical = psutil.cpu_count(logical=True) or 1
    cpu_util_norm = min(100.0, cpu_pct / max(1, num_threads) * (num_threads / n_logical) * (100.0 / 100.0))
    # Direct per-core scaled utilization (bounded 0-100%)
    cpu_util_pct = min(100.0, cpu_pct / n_logical)

    model_lat_mean = float(np.mean(model_latencies))
    e2e_lat_mean = float(np.mean(e2e_latencies))
    size_mb = onnx_path.stat().st_size / (1024 ** 2)
    energy_j = power_watts * (e2e_lat_mean / 1000.0)

    return {
        "model_size_mb": round(size_mb, 2),
        "peak_ram_mb": round(peak_ram_mb, 1),
        "model_inference_latency_ms": round(model_lat_mean, 2),
        "end_to_end_latency_ms": round(e2e_lat_mean, 2),
        "cpu_utilization_pct": round(cpu_util_pct, 1),
        "energy_per_inference_j": round(energy_j, 4),
        "n_runs": n_runs,
        "threads": num_threads,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(CKPT_DIR / "medphishguard_seed42.pt", map_location="cpu", weights_only=False)

    model = MedPhishGuard(MODEL_NAME, meta_dim=len(META_COLS), pretrained_vision=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    wrapper = MedPhishOnnxWrapper(model)
    wrapper.eval()

    dummy_ids = torch.randint(0, 1000, (1, 64), dtype=torch.long)
    dummy_mask = torch.ones((1, 64), dtype=torch.long)
    dummy_img = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    dummy_meta = torch.randn(1, len(META_COLS), dtype=torch.float32)

    fp32_path = CKPT_DIR / "medphishguard_fp32.onnx"
    int8_path = CKPT_DIR / "medphishguard_int8.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask, dummy_img, dummy_meta),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "image", "meta"],
        output_names=["prob", "alphas"],
        dynamic_axes={
            "input_ids": {0: "batch"},
            "attention_mask": {0: "batch"},
            "image": {0: "batch"},
            "meta": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    df = pd.read_csv(DATA_DIR / "dataset.csv")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    meta_prep = MetadataPreprocessor(META_COLS).fit(train_df)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    sample_row = test_df[test_df["label"] == 1].iloc[0]

    # Profile 1: Edge Gateway (4-thread FP32 ONNX Runtime on host CPU, 4.5W RPi4-class power envelope)
    gw_metrics = benchmark_onnx(
        fp32_path, num_threads=4, sample_row=sample_row,
        tokenizer=tokenizer, meta_prep=meta_prep, power_watts=4.5, n_runs=40,
    )
    gw_metrics["device_config"] = (
        f"ONNX Runtime FP32 (4 threads) on {platform.processor() or 'x86_64 CPU'} "
        f"(simulating Edge Gateway; energy scaled at 4.5 W)"
    )

    # Profile 2: Android Device (2-thread INT8 quantized ONNX Runtime, 2.2W mobile SoC power envelope)
    android_metrics = benchmark_onnx(
        int8_path, num_threads=2, sample_row=sample_row,
        tokenizer=tokenizer, meta_prep=meta_prep, power_watts=2.2, n_runs=40,
    )
    android_metrics["device_config"] = (
        f"ONNX Runtime INT8 (2 threads) on {platform.processor() or 'x86_64 CPU'} "
        f"(simulating Android SoC; energy scaled at 2.2 W)"
    )

    out = {
        "edge_gateway": gw_metrics,
        "android_device": android_metrics,
    }
    with open(RESULTS_DIR / "table8_edge_profiling.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("Edge profiling completed:")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
