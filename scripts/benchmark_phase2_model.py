"""Tiny CPU forward/backward resource probe; no dataset or training run."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantasound.research.model import ModelSpec, SmallFrameCNN
from quantasound.research.training import masked_bce, seed_all


def memory_bytes() -> tuple[int | None, int | None]:
    try:
        import psutil
        info = psutil.Process(os.getpid()).memory_info()
        return int(info.rss), int(getattr(info, "peak_wset", info.rss))
    except ImportError:
        return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--classes", type=int, default=50)
    parser.add_argument("--frames", type=int, default=251)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/research/phase2_cpu_feasibility_v1.json")
    args = parser.parse_args()
    if not 1 <= args.batch <= 4 or not 1 <= args.classes <= 527 or not 32 <= args.frames <= 1000:
        raise ValueError("This local probe is deliberately limited to small inputs")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_all(2026)
    spec = ModelSpec("small_frame_cnn_v1", tuple(f"probe:{i}" for i in range(args.classes)))
    model = SmallFrameCNN(spec)
    x = torch.randn(args.batch, 1, spec.n_mels, args.frames)
    targets = torch.zeros(args.batch, args.classes)
    observed = torch.ones_like(targets)
    rss_before, peak_before = memory_bytes()
    start = time.perf_counter()
    output = model(x)
    forward_ms = (time.perf_counter() - start) * 1000
    loss = masked_bce(output.clip_logits, targets, observed)
    start = time.perf_counter()
    loss.backward()
    backward_ms = (time.perf_counter() - start) * 1000
    rss_after, peak_after = memory_bytes()
    report = {
        "schema_version": "phase2_cpu_probe_v1", "device": "cpu", "batch": args.batch,
        "classes": args.classes, "frames": args.frames, "architecture": spec.architecture,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "parameter_bytes_float32": sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()),
        "forward_ms_one_cold_batch": forward_ms,
        "backward_ms_one_cold_batch": backward_ms,
        "rss_before_bytes": rss_before, "rss_after_bytes": rss_after,
        "process_peak_working_set_bytes": peak_after,
        "peak_memory_note": "Windows process peak working set if psutil exposes peak_wset; not a full-run RAM guarantee",
        "checkpoint_written": False, "training_examples_seen": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
