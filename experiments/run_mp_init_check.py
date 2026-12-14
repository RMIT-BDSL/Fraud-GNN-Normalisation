#!/usr/bin/env python3
"""
Revision Experiment 5 (R2 #1, R3 D1):
Full-Network (Message-Passing + Classification Head) Initialisation Check.

In the main factorial grid, weight initialisation (default, xavier, kaiming)
was applied only to the final linear classification head while message-passing
layers kept their PyTorch Geometric defaults. Reviewers 2 (#1) and 3 (D1) asked
whether initialising message-passing layers themselves produces non-trivial
effects or interacts with normalisation.

This script applies each initialisation scheme (`default`, `xavier`, `kaiming`)
to EVERY message-passing layer AND the classification head:
  - `default`: exact PyG layer reset_parameters() + PyTorch Linear default head
               (identical to the main grid's default baseline).
  - `xavier`:  Xavier uniform on every 2D linear weight matrix in convs & head,
               per-head Xavier uniform on GAT attention vectors (att_src,
               att_dst viewed per head with fan_in=out_channels, fan_out=1),
               and zero biases.
  - `kaiming`: Kaiming uniform (ReLU gain) on every 2D linear weight matrix in
               convs & head, per-head Kaiming uniform (LeakyReLU slope 0.2) on
               GAT attention vectors, and zero biases.

Design:
  - Datasets: elliptic (sparse, temporal) and yelp (dense, stratified)
  - Models:   GCN, GAT, SAGE
  - Inits:    default, xavier, kaiming  (scope = all_layers)
  - Norms:    none, layer, graph  (representing all 3 mechanistic classes:
              unnormalised, within-node, across-node per-feature std)
  - Seeds:    [1, 2, 3]
  -> 162 runs (~3.1 h on NVIDIA L4), fully balanced for two-way ANOVA
     (mp_init x norm) yielding eta^2_mp_init, eta^2_norm, eta^2_interaction.

Includes an automated pre-flight parameter audit confirming that message-passing
layer weights genuinely differ in scale across schemes before any training runs.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from run_grid import (GNN, HPARAMS, _train, bootstrap_eval, f1_at_percentiles,
                      load_care_gnn, load_elliptic, mad_metric,
                      stratified_split)


def mad_random(emb, sample=20000, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = emb.size(0)
    i = torch.randint(0, n, (sample,), generator=g)
    j = torch.randint(0, n, (sample,), generator=g)
    k = i != j
    a = F.normalize(emb[i[k]], dim=1)
    b = F.normalize(emb[j[k]], dim=1)
    return float((1 - (a * b).sum(1)).mean())


def apply_full_network_init(model: GNN, scheme: str) -> list:
    """Apply `scheme` across ALL message-passing layers and the output head.
    Returns list of (param_name, shape, std) for verification/auditing.

    Note on GAT attention vectors `att_src`/`att_dst`:
      In PyG, their shape is (1, heads, out_channels). Passing a 3D tensor
      directly to torch.nn.init.xavier_uniform_ or kaiming_uniform_ treats it
      like a Conv1d kernel (inflating fan_in by heads). Instead we initialise
      each head vector of length C with exact linear fan_in = C, fan_out = 1:
        - xavier:  Uniform(-sqrt(6 / (C + 1)), +sqrt(6 / (C + 1)))
        - kaiming: Uniform(-gain * sqrt(3 / C), +gain * sqrt(3 / C)),
                   gain = sqrt(2 / (1 + 0.2^2)) for LeakyReLU(0.2).
    """
    # Always start from clean library defaults (resets norms too)
    model.init = "default"
    model.reset_parameters()
    model.init = scheme

    modified = []
    if scheme == "default":
        for name, p in model.named_parameters():
            if any(name.startswith(pref) for pref in ("convs.", "head.")):
                modified.append((name, tuple(p.shape), float(p.detach().std())))
        return modified

    with torch.no_grad():
        for ci, conv in enumerate(model.convs):
            for pname, p in conv.named_parameters():
                full_name = f"convs.{ci}.{pname}"
                if "bias" in pname:
                    nn.init.zeros_(p)
                    modified.append((full_name, tuple(p.shape), float(p.std())))
                elif "att" in pname and p.dim() == 3:
                    # Per-head linear dot-product vector: shape (1, H, C)
                    c_dim = p.size(-1)
                    if scheme == "xavier":
                        bound = math.sqrt(6.0 / (c_dim + 1.0))
                    elif scheme == "kaiming":
                        gain = math.sqrt(2.0 / (1.0 + 0.2 ** 2))
                        bound = gain * math.sqrt(3.0 / c_dim)
                    else:
                        raise ValueError(scheme)
                    p.uniform_(-bound, bound)
                    modified.append((full_name, tuple(p.shape), float(p.std())))
                elif p.dim() >= 2:
                    if scheme == "xavier":
                        nn.init.xavier_uniform_(p)
                    elif scheme == "kaiming":
                        nn.init.kaiming_uniform_(p, nonlinearity="relu")
                    else:
                        raise ValueError(scheme)
                    modified.append((full_name, tuple(p.shape), float(p.std())))

        # Classification head
        if scheme == "xavier":
            nn.init.xavier_uniform_(model.head.weight)
            nn.init.zeros_(model.head.bias)
        elif scheme == "kaiming":
            nn.init.kaiming_uniform_(model.head.weight, nonlinearity="relu")
            nn.init.zeros_(model.head.bias)
        else:
            raise ValueError(scheme)
        modified.append(("head.weight", tuple(model.head.weight.shape),
                         float(model.head.weight.std())))
        modified.append(("head.bias", tuple(model.head.bias.shape),
                         float(model.head.bias.std())))

    # Hard sanity invariant: must have touched at least one weight per conv layer
    conv_weights = [n for n, sh, _ in modified if n.startswith("convs.") and len(sh) >= 2]
    assert len(conv_weights) >= len(model.convs), (
        f"Expected >= {len(model.convs)} conv weight tensors re-initialised for "
        f"{model.arch}, got {conv_weights}"
    )
    return modified


def audit_init_schemes(models=("GCN", "GAT", "SAGE")):
    """Pre-flight verification that default, xavier, and kaiming actually
    modify message-passing weights cleanly for all architectures."""
    print("=== PRE-FLIGHT AUDIT: Full-Network Initialisation Weight Stds ===")
    for arch in models:
        stds = {}
        for scheme in ("default", "xavier", "kaiming"):
            torch.manual_seed(42)
            h = 32 if arch == "GAT" else 128
            m = GNN(arch, 32, h, 64, 2, 0.2, "graph", init="default")
            info = apply_full_network_init(m, scheme)
            stds[scheme] = {name: (sh, s) for name, sh, s in info if len(sh) >= 2}
        print(f"  {arch}:")
        for pname in stds["default"]:
            sh = stds["default"][pname][0]
            sd_d = stds["default"][pname][1]
            sd_x = stds["xavier"][pname][1]
            sd_k = stds["kaiming"][pname][1]
            print(f"    {pname:28s} {str(sh):14s}  "
                  f"def={sd_d:.4f}  xav={sd_x:.4f}  kai={sd_k:.4f}")
        # Verify xavier and kaiming differ in scale on conv weights
        conv_keys = [k for k in stds["xavier"] if k.startswith("convs.")]
        max_diff = max(abs(stds["xavier"][k][1] - stds["kaiming"][k][1]) for k in conv_keys)
        assert max_diff > 1e-3, f"Xavier and Kaiming produced identical conv stds for {arch}!"
    print("  Pre-flight audit PASSED.\n")


def two_way_anova(df_sub: pd.DataFrame):
    """Balanced two-way ANOVA (mp_init x norm) with replication over seeds."""
    counts = df_sub.groupby(["mp_init", "norm"]).size()
    n_init = df_sub["mp_init"].nunique()
    n_norm = df_sub["norm"].nunique()
    if len(counts) != n_init * n_norm or counts.min() < 2 or counts.nunique() != 1:
        return None
    r = int(counts.iloc[0])
    grand = df_sub["auprc"].mean()
    ss_total = float(((df_sub["auprc"] - grand) ** 2).sum())

    init_means = df_sub.groupby("mp_init")["auprc"].mean()
    norm_means = df_sub.groupby("norm")["auprc"].mean()
    cell_means = df_sub.groupby(["mp_init", "norm"])["auprc"].mean()

    ss_init = float(n_norm * r * ((init_means - grand) ** 2).sum())
    ss_norm = float(n_init * r * ((norm_means - grand) ** 2).sum())

    ss_inter = 0.0
    for (ii, nn_), cm in cell_means.items():
        ss_inter += r * (cm - init_means[ii] - norm_means[nn_] + grand) ** 2
    ss_resid = max(0.0, ss_total - ss_init - ss_norm - ss_inter)

    df_i = n_init - 1
    df_n = n_norm - 1
    df_in = df_i * df_n
    df_e = n_init * n_norm * (r - 1)
    ms_e = ss_resid / df_e if df_e > 0 else float("nan")

    def fp(ss, df1):
        if ms_e <= 0 or not np.isfinite(ms_e):
            return float("nan"), float("nan")
        fval = (ss / df1) / ms_e
        return float(fval), float(stats.f.sf(fval, df1, df_e))

    F_i, p_i = fp(ss_init, df_i)
    F_n, p_n = fp(ss_norm, df_n)
    F_in, p_in = fp(ss_inter, df_in)

    return dict(
        n_runs=len(df_sub),
        eta2_init=ss_init / ss_total if ss_total > 0 else 0.0,
        eta2_norm=ss_norm / ss_total if ss_total > 0 else 0.0,
        eta2_inter=ss_inter / ss_total if ss_total > 0 else 0.0,
        F_init=F_i, p_init=p_i,
        F_norm=F_n, p_norm=p_n,
        F_inter=F_in, p_inter=p_in,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--datasets", nargs="+", default=["elliptic", "yelp"],
                    choices=["elliptic", "yelp", "amazon"])
    ap.add_argument("--models", nargs="+", default=["GCN", "GAT", "SAGE"])
    ap.add_argument("--inits", nargs="+", default=["default", "xavier", "kaiming"],
                    choices=["default", "xavier", "kaiming"])
    ap.add_argument("--norms", nargs="+", default=["none", "layer", "graph"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--epochs", type=int, default=None,
                    help="Optional epoch override (for fast smoke tests only).")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    O = Path(args.out)
    O.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    audit_init_schemes(args.models)

    for ds in args.datasets:
        base = (load_elliptic(args.data_root) if ds == "elliptic"
                else load_care_gnn(args.data_root, ds))
        print(f"\nLoaded {ds}: {base.x.size(0)} nodes, {base.edge_index.size(1)} directed edges, "
              f"{base.x.size(1)} feats")

        todo = [(m, ini, nrm, s)
                for m in args.models
                for ini in args.inits
                for nrm in args.norms
                for s in args.seeds]

        for k, (m, ini, nrm, s) in enumerate(todo, 1):
            f = O / f"{ds}_{m}_mp{ini}_{nrm}_seed{s}.json"
            if f.exists():
                print(f"[{k}/{len(todo)}] skip {f.name}")
                continue

            data = base if ds == "elliptic" else stratified_split(base.clone(), seed=s)
            hp = HPARAMS[ds][m]

            torch.manual_seed(s)
            if device == "cuda":
                torch.cuda.manual_seed_all(s)
            np.random.seed(s)

            X = data.x.to(device)
            EI = data.edge_index.to(device)
            Y = data.y.clamp(min=0).to(device)
            trm = data.train_mask.to(device)
            vam = data.val_mask.to(device)
            tem = data.test_mask.to(device)

            model = GNN(
                m, X.size(1), hp["hidden"], hp["emb"], hp["layers"],
                hp["dropout"], nrm, init="default",
                aggregator=hp.get("aggr", "mean"),
            ).to(device)
            apply_full_network_init(model, ini)

            t0 = time.time()
            n_epochs = args.epochs if args.epochs is not None else hp["epochs"]
            _train(model, X, EI, Y, trm | vam, n_epochs, hp["lr"])
            train_time = time.time() - t0

            model.eval()
            with torch.no_grad():
                logits, emb = model(X, EI, return_emb=True)
                prob = F.softmax(logits, dim=1)[:, 1]

            yt = Y[tem].cpu().numpy()
            ys = prob[tem].cpu().numpy()

            res = dict(
                dataset=ds,
                model=m,
                init_scope="all_layers",
                mp_init=ini,
                norm=nrm,
                seed=s,
                auc=float(roc_auc_score(yt, ys)),
                auprc=float(average_precision_score(yt, ys)),
                mad=mad_metric(emb.cpu(), data.edge_index),
                mad_random=mad_random(emb.cpu()),
                train_time_s=round(train_time, 1),
            )
            res.update({f"boot_{kk}": v for kk, v in
                        bootstrap_eval(yt, ys, seed=s).items()})
            res.update(f1_at_percentiles(yt, ys))

            f.write_text(json.dumps(res, indent=1))
            print(f"[{k}/{len(todo)}] {ds:8s} {m:4s} mp_{ini:7s} {nrm:5s} s{s}  "
                  f"AUPRC={res['auprc']:.4f} AUC={res['auc']:.4f} "
                  f"MADrand={res['mad_random']:.4f} ({res['train_time_s']:.0f}s)")

            del model, X, EI, Y, trm, vam, tem, logits, emb, prob
            if device == "cuda":
                torch.cuda.empty_cache()

    rows = [json.loads(p.read_text()) for p in sorted(O.glob("*.json"))]
    df = pd.DataFrame(rows)
    csv_path = O.parent / "mp_init_check.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nMerged {len(df)} runs -> {csv_path}")
    if not len(df):
        return

    print("\n=== SUMMARY: Full-Network Init Mean AUPRC (dataset x model x norm x mp_init) ===")
    piv = df.pivot_table(index=["dataset", "model", "norm"], columns="mp_init", values="auprc")
    order = [c for c in ["default", "xavier", "kaiming"] if c in piv.columns]
    piv = piv[order]
    piv["spread"] = piv.max(axis=1) - piv.min(axis=1)
    print(piv.round(4).to_string())

    print("\n=== TWO-WAY ANOVA: mp_init x norm (effect sizes eta^2) ===")
    for (ds, m), g in df.groupby(["dataset", "model"]):
        an = two_way_anova(g)
        if an is None:
            continue
        print(f"  {ds:8s} {m:4s} (n={an['n_runs']:2d}): "
              f"eta2(mp_init)={an['eta2_init']:.3f} (p={an['p_init']:.4f})  "
              f"eta2(norm)={an['eta2_norm']:.3f} (p={an['p_norm']:.4f})  "
              f"eta2(inter)={an['eta2_inter']:.3f} (p={an['p_inter']:.4f})")


if __name__ == "__main__":
    main()
