#!/usr/bin/env python3
"""
Revision Experiment 1 (Reviewer 3, D7): Computational Overhead Profiling.

Systematically profiles hardware cost across all 3 datasets x 3 architectures x
5 normalisation operators on the exact hardware class reported in the paper
(NVIDIA L4 GPU):
  - Parameter count (n_params)
  - Training step wall-clock latency (ms/epoch, mean & std over timed steps)
  - Inference forward-pass latency (ms/pass, mean & std over timed passes)
  - Peak GPU memory allocated during training (MB) and inference (MB)
  - Optional: merges empirical total train_time_s from existing grid CSVs

Additionally runs a GAT dense-graph hidden-width memory probe (hidden in
16, 32, 64, 96, 128 with 4 attention heads on YelpChi and Amazon) to document
the exact VRAM footprint and memory wall motivating the reduced GAT width
(Reviewer 1 W2, Reviewer 3 D7).

Design goals:
  - Resume-safe per-config JSONs -> merged into overhead_profile.csv &
    gat_memory_probe.csv.
  - Proper CUDA warm-up, synchronisation, and peak-memory resets before every
    measurement to avoid allocator or lazy-init contamination.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric

from run_grid import (GNN, HPARAMS, WEIGHT_DECAY, load_care_gnn, load_elliptic,
                      stratified_split)


def _sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()


def _reset_mem(device: str):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_mb(device: str) -> float:
    if device == "cuda":
        return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
    return float("nan")


def profile_config(data, dataset, arch, norm, device,
                   hidden=None, emb=None, layers=None,
                   warmup=5, train_iters=20, infer_iters=50):
    """Profile training step time, inference latency, and peak VRAM for one
    (dataset, arch, norm, hidden) configuration. Cleanly catches OOM."""
    hp = dict(HPARAMS[dataset][arch])
    if hidden is not None:
        hp["hidden"] = hidden
    if emb is not None:
        hp["emb"] = emb
    if layers is not None:
        hp["layers"] = layers

    torch.manual_seed(0)
    np.random.seed(0)
    _reset_mem(device)

    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    base_res = dict(
        dataset=dataset,
        model=arch,
        norm=norm,
        hidden=int(hp["hidden"]),
        concat_hidden=int(hp["hidden"] * (4 if arch == "GAT" else 1)),
        emb=int(hp["emb"]),
        layers=int(hp["layers"]),
        epochs=int(hp["epochs"]),
        n_nodes=int(data.x.size(0)),
        n_edges=int(data.edge_index.size(1)),
        n_feats=int(data.x.size(1)),
        gpu_name=gpu_name,
        torch_version=torch.__version__,
        pyg_version=torch_geometric.__version__,
        oom=False,
    )

    model = opt = x = ei = y = train_mask = out = loss = None
    try:
        x = data.x.to(device)
        ei = data.edge_index.to(device)
        y = data.y.clamp(min=0).to(device)
        train_mask = (data.train_mask | data.val_mask).to(device)

        model = GNN(
            arch, x.size(1), hp["hidden"], hp["emb"], hp["layers"],
            hp["dropout"], norm, init="default",
            aggregator=hp.get("aggr", "mean"),
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=hp["lr"],
                               weight_decay=WEIGHT_DECAY)
        n_params = sum(p.numel() for p in model.parameters())
        base_res["n_params"] = int(n_params)

        # ---- Phase 1: Training warm-up + peak training VRAM + step latency ----
        # Warm-up populates GCNConv cached adjacency and CUDA kernels.
        model.train()
        for _ in range(warmup):
            opt.zero_grad(set_to_none=True)
            out = model(x, ei)
            loss = F.cross_entropy(out[train_mask], y[train_mask])
            loss.backward()
            opt.step()
        _sync(device)

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_times_ms = []
        for _ in range(train_iters):
            _sync(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            out = model(x, ei)
            loss = F.cross_entropy(out[train_mask], y[train_mask])
            loss.backward()
            opt.step()
            _sync(device)
            train_times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_train_mb = _peak_mb(device)

        # ---- Phase 2: Inference warm-up + peak inference VRAM + latency ----
        # Drop optimizer/gradients/labels before measuring inference footprint.
        opt = out = loss = y = train_mask = None
        model.zero_grad(set_to_none=True)
        _reset_mem(device)

        model.eval()
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x, ei)
        _sync(device)

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        infer_times_ms = []
        with torch.no_grad():
            for _ in range(infer_iters):
                _sync(device)
                t0 = time.perf_counter()
                _ = model(x, ei)
                _sync(device)
                infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_infer_mb = _peak_mb(device)

        base_res.update(
            train_step_ms_mean=round(float(np.mean(train_times_ms)), 3),
            train_step_ms_std=round(float(np.std(train_times_ms)), 3),
            est_train_total_s=round(float(np.mean(train_times_ms)) * hp["epochs"] / 1000.0, 2),
            infer_ms_mean=round(float(np.mean(infer_times_ms)), 3),
            infer_ms_std=round(float(np.std(infer_times_ms)), 3),
            peak_train_mem_mb=peak_train_mb,
            peak_infer_mem_mb=peak_infer_mb,
        )
    except torch.cuda.OutOfMemoryError:
        base_res["oom"] = True
        base_res.update(
            n_params=base_res.get("n_params", -1),
            train_step_ms_mean=float("nan"),
            train_step_ms_std=float("nan"),
            est_train_total_s=float("nan"),
            infer_ms_mean=float("nan"),
            infer_ms_std=float("nan"),
            peak_train_mem_mb=float("nan"),
            peak_infer_mem_mb=float("nan"),
        )
    finally:
        # Explicitly drop all local tensor/module references before emptying cache
        model = opt = x = ei = y = train_mask = out = loss = None
        _reset_mem(device)

    return base_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--datasets", nargs="+", default=["elliptic", "yelp", "amazon"])
    ap.add_argument("--models", nargs="+", default=["GCN", "GAT", "SAGE"])
    ap.add_argument("--norms", nargs="+", default=["none", "batch", "layer", "graph", "pair"])
    ap.add_argument("--gat-probe-widths", nargs="+", type=int, default=[16, 32, 64, 96, 128],
                    help="Per-head hidden widths (4 heads) for GAT VRAM probe on dense graphs.")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--train-iters", type=int, default=20)
    ap.add_argument("--infer-iters", type=int, default=50)
    ap.add_argument("--skip-gat-probe", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    O = Path(args.out)
    main_dir = O / "main"
    probe_dir = O / "gat_probe"
    main_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})")

    loaded = {}
    for ds in args.datasets:
        if ds == "elliptic":
            data = load_elliptic(args.data_root)
        else:
            data = stratified_split(load_care_gnn(args.data_root, ds), seed=1)
        loaded[ds] = data
        print(f"\nLoaded {ds}: {data.x.size(0)} nodes, {data.edge_index.size(1)} directed edges, "
              f"{data.x.size(1)} feats")

        for m in args.models:
            for nrm in args.norms:
                f = main_dir / f"{ds}_{m}_{nrm}.json"
                if f.exists():
                    print(f"  skip {f.name}")
                    continue
                res = profile_config(
                    data, ds, m, nrm, device,
                    warmup=args.warmup,
                    train_iters=args.train_iters,
                    infer_iters=args.infer_iters,
                )
                f.write_text(json.dumps(res, indent=1))
                if res["oom"]:
                    print(f"  {ds:8s} {m:4s} {nrm:5s} -> OOM")
                else:
                    print(f"  {ds:8s} {m:4s} {nrm:5s}  "
                          f"params={res['n_params']:7d}  "
                          f"train={res['train_step_ms_mean']:6.1f}ms/ep  "
                          f"infer={res['infer_ms_mean']:6.2f}ms  "
                          f"VRAM(tr/inf)={res['peak_train_mem_mb']:7.1f}/{res['peak_infer_mem_mb']:7.1f} MB")

    main_rows = [json.loads(p.read_text()) for p in sorted(main_dir.glob("*.json"))]
    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(O.parent / "overhead_profile.csv", index=False)
    print(f"\nMerged {len(df_main)} main profile runs -> {O.parent / 'overhead_profile.csv'}")

    # ---- GAT dense-graph hidden-width VRAM probe ----
    if not args.skip_gat_probe:
        print("\n=== GAT Dense-Graph Width Memory Probe (4 heads, norm=graph) ===")
        for ds in [d for d in ("yelp", "amazon") if d in loaded]:
            data = loaded[ds]
            for h in args.gat_probe_widths:
                f = probe_dir / f"{ds}_GAT_h{h}_graph.json"
                if f.exists():
                    print(f"  skip {f.name}")
                    continue
                res = profile_config(
                    data, ds, "GAT", "graph", device,
                    hidden=h, warmup=3, train_iters=10, infer_iters=20,
                )
                f.write_text(json.dumps(res, indent=1))
                if res["oom"]:
                    print(f"  {ds:7s} GAT h={h:3d} (concat={h*4:3d}) -> OOM")
                else:
                    print(f"  {ds:7s} GAT h={h:3d} (concat={h*4:3d})  "
                          f"train={res['train_step_ms_mean']:6.1f}ms/ep  "
                          f"infer={res['infer_ms_mean']:6.2f}ms  "
                          f"VRAM(tr/inf)={res['peak_train_mem_mb']:7.1f}/{res['peak_infer_mem_mb']:7.1f} MB")

        probe_rows = [json.loads(p.read_text()) for p in sorted(probe_dir.glob("*.json"))]
        df_probe = pd.DataFrame(probe_rows)
        df_probe.to_csv(O.parent / "gat_memory_probe.csv", index=False)
        print(f"Merged {len(df_probe)} GAT probe runs -> {O.parent / 'gat_memory_probe.csv'}")

    if len(df_main):
        valid = df_main[~df_main["oom"].fillna(False)]
        print("\n=== SUMMARY: Overhead by Dataset x Architecture (mean over norms) ===")
        cols = ["n_params", "train_step_ms_mean", "infer_ms_mean",
                "peak_train_mem_mb", "peak_infer_mem_mb"]
        print(valid.groupby(["dataset", "model"])[cols].mean().round(2).to_string())
        print("\n=== SUMMARY: Relative Norm Overhead (ms/epoch vs none) ===")
        p = valid.pivot_table(index=["dataset", "model"], columns="norm",
                              values="train_step_ms_mean")
        if "none" in p.columns:
            rel = p.div(p["none"], axis=0)
            print(rel.round(3).to_string())


if __name__ == "__main__":
    main()
