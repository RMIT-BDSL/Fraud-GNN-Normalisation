#!/usr/bin/env python3
"""
Revision Experiment 2 (R1 W2/Sug 3, R2 #4, R3 D5):
Decoupling Split Variance from Model/Initialisation Stochasticity for GAT on Amazon.

In the main grid on Amazon, a single seed controlled BOTH the stratified
60/20/20 split and PyTorch/NumPy model initialisation + dropout. GAT AUPRC
ranged from 0.079 to 0.875 across runs, with seed 2 systematically high and
seeds 1 and 3 low.

This script decouples the two variance sources via a full crossed factorial
design on Amazon GAT:
    split_seed in {0, 1, 2, 3, 4}  -> exact same 5 stratified splits as main grid
    model_seed in {0, 1, 2}        -> 3 independent weight-init / dropout seeds
    norm       in {none, batch, layer, graph, pair}

75 runs total (~2.8 h on NVIDIA L4). Every run records:
  - AUPRC, AUC, bootstrap CIs, high-confidence operating-point metrics
  - MAD (adjacent) and MAD_random (random-pair baseline)
  - Split diagnostics (n_test_pos, mean test-pos degree)
  - Training dynamics (final training loss, best/last logits std)

At completion, prints:
  1. Mean +/- std (and min/max) per normalisation operator (R1 Sug 3).
  2. Exact two-way variance decomposition (split vs. model vs. residual) via
     Type-I/balanced ANOVA (eta^2_split, eta^2_model, F-tests, and random-effects
     variance components sigma^2_split vs. sigma^2_model) per norm and pooled.
  3. Split-by-model AUPRC tables showing directly whether split_seed=2 or
     model_seed=2 drove the main-grid spike.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from run_grid import (GNN, HPARAMS, WEIGHT_DECAY, bootstrap_eval,
                      f1_at_percentiles, load_care_gnn, mad_metric,
                      stratified_split)


def mad_random(emb, sample=20000, seed=0):
    """Mean cosine distance between RANDOM node pairs (identical to run_grid)."""
    g = torch.Generator().manual_seed(seed)
    n = emb.size(0)
    i = torch.randint(0, n, (sample,), generator=g)
    j = torch.randint(0, n, (sample,), generator=g)
    k = i != j
    a = F.normalize(emb[i[k]], dim=1)
    b = F.normalize(emb[j[k]], dim=1)
    return float((1 - (a * b).sum(1)).mean())


def train_and_record(model, x, ei, y, train_mask, epochs, lr):
    """Exact same training loop as run_grid._train, additionally returning final
    training cross-entropy loss for collapse/convergence diagnostics."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    last_loss = float("nan")
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(x, ei)
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
    return last_loss


def variance_decomposition(df_sub: pd.DataFrame):
    """Balanced two-way ANOVA (split_seed x model_seed) with one observation per
    cell. Since there is 1 obs per (split, model) cell, the interaction SS serves
    as the residual error term for testing both main effects and estimating
    random-effects variance components."""
    piv = df_sub.pivot(index="split_seed", columns="model_seed", values="auprc")
    if piv.isna().any().any() or piv.shape[0] < 2 or piv.shape[1] < 2:
        return None
    Y = piv.values  # shape (S, M)
    S, M = Y.shape
    grand = Y.mean()
    row_means = Y.mean(axis=1, keepdims=True)
    col_means = Y.mean(axis=0, keepdims=True)

    ss_total = float(((Y - grand) ** 2).sum())
    ss_split = float((M * (row_means - grand) ** 2).sum())
    ss_model = float((S * (col_means - grand) ** 2).sum())
    ss_resid = max(0.0, ss_total - ss_split - ss_model)

    df_s = S - 1
    df_m = M - 1
    df_r = (S - 1) * (M - 1)

    ms_s = ss_split / df_s
    ms_m = ss_model / df_m
    ms_r = ss_resid / df_r if df_r > 0 else float("nan")

    from scipy import stats
    F_s = ms_s / ms_r if ms_r > 0 else float("inf")
    F_m = ms_m / ms_r if ms_r > 0 else float("inf")
    p_s = float(stats.f.sf(F_s, df_s, df_r)) if np.isfinite(F_s) else 0.0
    p_m = float(stats.f.sf(F_m, df_m, df_r)) if np.isfinite(F_m) else 0.0

    # Random-effects variance component estimates (truncated at 0)
    var_split = max(0.0, (ms_s - ms_r) / M)
    var_model = max(0.0, (ms_m - ms_r) / S)
    var_resid = ms_r
    var_tot = var_split + var_model + var_resid

    return dict(
        S=S, M=M,
        eta2_split=ss_split / ss_total if ss_total > 0 else 0.0,
        eta2_model=ss_model / ss_total if ss_total > 0 else 0.0,
        eta2_resid=ss_resid / ss_total if ss_total > 0 else 0.0,
        F_split=F_s, p_split=p_s,
        F_model=F_m, p_model=p_m,
        vc_split_frac=var_split / var_tot if var_tot > 0 else 0.0,
        vc_model_frac=var_model / var_tot if var_tot > 0 else 0.0,
        vc_resid_frac=var_resid / var_tot if var_tot > 0 else 0.0,
        std_split=float(np.sqrt(var_split)),
        std_model=float(np.sqrt(var_model)),
        std_resid=float(np.sqrt(var_resid)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--dataset", default="amazon", choices=["amazon", "yelp"])
    ap.add_argument("--models", nargs="+", default=["GAT"])
    ap.add_argument("--norms", nargs="+", default=["none", "batch", "layer", "graph", "pair"])
    ap.add_argument("--split-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4],
                    help="Seeds controlling the 60/20/20 stratified split.")
    ap.add_argument("--model-seeds", nargs="+", type=int, default=[0, 1, 2],
                    help="Independent seeds controlling model init & dropout.")
    ap.add_argument("--init", default="default", choices=["default", "xavier", "kaiming"])
    ap.add_argument("--epochs", type=int, default=None,
                    help="Optional epoch override (for fast smoke tests only).")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    O = Path(args.out)
    O.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    base = load_care_gnn(args.data_root, args.dataset)
    n_nodes = base.x.size(0)
    deg = torch.bincount(base.edge_index[0], minlength=n_nodes).float()
    print(f"{args.dataset}: {n_nodes} nodes, {base.edge_index.size(1)} directed edges, "
          f"{int((base.y == 1).sum())} positive nodes ({100.0 * float((base.y == 1).float().mean()):.2f}%)")

    # Pre-verify that distinct split seeds produce genuinely distinct test sets
    split_cache = {}
    for ss in args.split_seeds:
        d = stratified_split(base.clone(), seed=ss)
        assert not (d.train_mask & d.val_mask).any()
        assert not (d.train_mask & d.test_mask).any()
        assert not (d.val_mask & d.test_mask).any()
        split_cache[ss] = d
    if len(args.split_seeds) >= 2:
        s0, s1 = args.split_seeds[0], args.split_seeds[1]
        assert not torch.equal(split_cache[s0].test_mask, split_cache[s1].test_mask), \
            "Distinct split seeds produced identical test masks!"

    todo = [(m, nrm, ss, ms)
            for m in args.models
            for nrm in args.norms
            for ss in args.split_seeds
            for ms in args.model_seeds]

    for k, (m, nrm, ss, ms) in enumerate(todo, 1):
        f = O / f"{args.dataset}_{m}_{args.init}_{nrm}_split{ss}_mseed{ms}.json"
        if f.exists():
            print(f"[{k}/{len(todo)}] skip {f.name}")
            continue

        data = split_cache[ss]
        hp = HPARAMS[args.dataset][m]

        # Decoupled model RNG: split_seed does NOT touch torch/numpy global RNG
        torch.manual_seed(ms)
        if device == "cuda":
            torch.cuda.manual_seed_all(ms)
        np.random.seed(ms)

        X = data.x.to(device)
        EI = data.edge_index.to(device)
        Y = data.y.clamp(min=0).to(device)
        trm = data.train_mask.to(device)
        vam = data.val_mask.to(device)
        tem = data.test_mask.to(device)

        model = GNN(
            m, X.size(1), hp["hidden"], hp["emb"], hp["layers"],
            hp["dropout"], nrm, init=args.init,
            aggregator=hp.get("aggr", "mean"),
        ).to(device)

        t0 = time.time()
        n_epochs = args.epochs if args.epochs is not None else hp["epochs"]
        final_loss = train_and_record(model, X, EI, Y, trm | vam, n_epochs, hp["lr"])
        train_time = time.time() - t0

        model.eval()
        with torch.no_grad():
            logits, emb = model(X, EI, return_emb=True)
            prob = F.softmax(logits, dim=1)[:, 1]

        yt = Y[tem].cpu().numpy()
        ys = prob[tem].cpu().numpy()
        test_pos_mask = data.test_mask & (data.y == 1)

        res = dict(
            dataset=args.dataset,
            model=m,
            init=args.init,
            norm=nrm,
            split_seed=ss,
            model_seed=ms,
            n_test=int(data.test_mask.sum()),
            n_test_pos=int(test_pos_mask.sum()),
            test_pos_mean_deg=round(float(deg[test_pos_mask].mean()), 2),
            final_train_loss=round(final_loss, 5),
            prob_std=round(float(np.std(ys)), 5),
            auc=float(roc_auc_score(yt, ys)),
            auprc=float(average_precision_score(yt, ys)),
            mad=mad_metric(emb.cpu(), data.edge_index),
            mad_random=mad_random(emb.cpu()),
            train_time_s=round(train_time, 1),
        )
        res.update({f"boot_{kk}": v for kk, v in
                    bootstrap_eval(yt, ys, seed=ss * 100 + ms).items()})
        res.update(f1_at_percentiles(yt, ys))

        f.write_text(json.dumps(res, indent=1))
        print(f"[{k}/{len(todo)}] {m} {nrm:5s} split={ss} mseed={ms}  "
              f"AUPRC={res['auprc']:.4f} AUC={res['auc']:.4f} "
              f"MADrand={res['mad_random']:.4f} loss={res['final_train_loss']:.4f} "
              f"({res['train_time_s']:.0f}s)")

        del model, X, EI, Y, trm, vam, tem, logits, emb, prob
        if device == "cuda":
            torch.cuda.empty_cache()

    rows = [json.loads(p.read_text()) for p in sorted(O.glob("*.json"))]
    df = pd.DataFrame(rows)
    csv_path = O.parent / f"gat_split_decouple_{args.dataset}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nMerged {len(df)} runs -> {csv_path}")
    if not len(df):
        return

    print("\n=== SUMMARY: AUPRC Mean +/- Std by Norm (across all split x model seeds) ===")
    for (m, nrm), g in df.groupby(["model", "norm"]):
        print(f"  {m:4s} {nrm:6s} (n={len(g):2d}): "
              f"mean={g.auprc.mean():.4f} +/- {g.auprc.std(ddof=1):.4f}  "
              f"[min={g.auprc.min():.4f}, max={g.auprc.max():.4f}]  "
              f"MADrand={g.mad_random.mean():.4f}")

    print("\n=== VARIANCE DECOMPOSITION: Split Seed vs. Model Seed (per Norm) ===")
    for (m, nrm), g in df.groupby(["model", "norm"]):
        vd = variance_decomposition(g)
        if vd is None:
            continue
        print(f"  {m:4s} {nrm:6s}: "
              f"eta2(split)={vd['eta2_split']:.3f} (F={vd['F_split']:5.2f}, p={vd['p_split']:.4f})  "
              f"eta2(model)={vd['eta2_model']:.3f} (F={vd['F_model']:5.2f}, p={vd['p_model']:.4f})  "
              f"eta2(resid)={vd['eta2_resid']:.3f}  |  "
              f"VC(split/model/resid)={vd['vc_split_frac']:.2f}/{vd['vc_model_frac']:.2f}/{vd['vc_resid_frac']:.2f}")

    print("\n=== SPLIT x MODEL TABLES (AUPRC) ===")
    for (m, nrm), g in df.groupby(["model", "norm"]):
        piv = g.pivot(index="split_seed", columns="model_seed", values="auprc")
        mcols = list(piv.columns)
        piv["split_mean"] = piv[mcols].mean(axis=1)
        piv["split_std"] = piv[mcols].std(axis=1, ddof=1)
        print(f"\n  {m} / {nrm}:")
        print(piv.round(4).to_string())

    # Pooled three-way variance breakdown (norm, split_seed, model_seed)
    for m, gm in df.groupby("model"):
        if gm["norm"].nunique() >= 2 and gm["split_seed"].nunique() >= 2 and gm["model_seed"].nunique() >= 2:
            grand = gm["auprc"].mean()
            ss_tot = float(((gm["auprc"] - grand) ** 2).sum())
            if ss_tot > 0:
                ss_norm = float(sum(len(g) * (g["auprc"].mean() - grand) ** 2
                                    for _, g in gm.groupby("norm")))
                ss_split = float(sum(len(g) * (g["auprc"].mean() - grand) ** 2
                                     for _, g in gm.groupby("split_seed")))
                ss_model = float(sum(len(g) * (g["auprc"].mean() - grand) ** 2
                                     for _, g in gm.groupby("model_seed")))
                print(f"\n=== POOLED MAIN-EFFECT SHARE ({m}, n={len(gm)}) ===")
                print(f"  eta2(norm)       = {ss_norm / ss_tot:.3f}")
                print(f"  eta2(split_seed) = {ss_split / ss_tot:.3f}")
                print(f"  eta2(model_seed) = {ss_model / ss_tot:.3f}")
                print(f"  eta2(inter+res)  = {max(0.0, 1.0 - (ss_norm + ss_split + ss_model) / ss_tot):.3f}")


if __name__ == "__main__":
    main()
