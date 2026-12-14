#!/usr/bin/env python3
"""
Revision Experiment 4 (R1 W2/Sug 2, R2 #2, R3 D2):
Hyperparameter Sensitivity & Robustness Check on YelpChi and Amazon.

Reviewers noted that hyperparameters were tuned exclusively on Elliptic and
reused on YelpChi and Amazon (with GAT hidden width reduced to 32x4=128 to fit
GPU memory), raising the concern that normalisation rankings could depend on
the chosen learning rate or hidden dimension.

This script conducts two complementary robustness arms on YelpChi and Amazon
(all 3 architectures x all 5 normalisation operators x seeds [1, 2, 3], matching
the main grid's no-convergence seed protocol so baseline lr=5e-4, concat_hidden=128
rows from yelp_all.csv / amazon_all.csv align directly):

  Arm 1 (`lr`):
      Varies learning rate across a 50x span flanking the baseline 5e-4:
        lr = 1e-4 (0.2x baseline, conservative)
        lr = 5e-3 (10x baseline, canonical GAT/GNN default)
      (Pass --include-baseline to also re-run lr=5e-4 inside this script.)

  Arm 2 (`width`):
      Varies hidden layer capacity at baseline lr=5e-4:
        scale 0.5x: GCN/SAGE hidden=64,  GAT hidden=16 (4 heads -> 64 concat)
        scale 2.0x: GCN/SAGE hidden=256, GAT hidden=64 (4 heads -> 256 concat)
      Directly tests whether doubling GAT's per-head width (32 -> 64) changes
      its performance or normalisation ranking. Cleanly logs OOM if encountered.

Outputs:
  - Resume-safe per-run JSONs -> merged into hparam_sensitivity.csv
  - Automatic ranking-consistency summary (Spearman rho of norm means vs.
    baseline, plus best-norm check across every LR and width setting).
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
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from run_grid import (GNN, HPARAMS, _train, bootstrap_eval, f1_at_percentiles,
                      load_care_gnn, mad_metric, stratified_split)


def mad_random(emb, sample=20000, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = emb.size(0)
    i = torch.randint(0, n, (sample,), generator=g)
    j = torch.randint(0, n, (sample,), generator=g)
    k = i != j
    a = F.normalize(emb[i[k]], dim=1)
    b = F.normalize(emb[j[k]], dim=1)
    return float((1 - (a * b).sum(1)).mean())


def lr_tag(lr: float) -> str:
    return f"{lr:.3g}".replace(".", "p").replace("e-0", "em").replace("e-", "em").replace("+", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--datasets", nargs="+", default=["yelp", "amazon"],
                    choices=["yelp", "amazon"])
    ap.add_argument("--models", nargs="+", default=["GCN", "SAGE", "GAT"])
    ap.add_argument("--norms", nargs="+", default=["none", "batch", "layer", "graph", "pair"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--init", default="default", choices=["default", "xavier", "kaiming"])
    ap.add_argument("--arm", default="all", choices=["lr", "width", "all"],
                    help="Run learning-rate sweep, hidden-width sweep, or both.")
    ap.add_argument("--lrs", nargs="+", type=float, default=[1e-4, 5e-3],
                    help="Learning rates for the lr arm (baseline 5e-4 is in main grid).")
    ap.add_argument("--width-scales", nargs="+", type=float, default=[0.5, 2.0],
                    help="Hidden-width multipliers relative to baseline (0.5->64, 2.0->256 concat).")
    ap.add_argument("--include-baseline", action="store_true",
                    help="Also re-run baseline (lr=5e-4, scale=1.0) inside this script.")
    ap.add_argument("--grid-dir", default=None,
                    help="Optional dir containing yelp_all.csv & amazon_all.csv for summary join.")
    ap.add_argument("--epochs", type=int, default=None,
                    help="Optional epoch override (for fast smoke tests only).")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    O = Path(args.out)
    O.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    # Build list of (arm_label, lr_override, width_scale) settings
    settings = []
    if args.include_baseline:
        settings.append(("baseline", None, 1.0))
    if args.arm in ("lr", "all"):
        for lr in args.lrs:
            settings.append(("lr", lr, 1.0))
    if args.arm in ("width", "all"):
        for sc in args.width_scales:
            settings.append(("width", None, sc))

    for ds in args.datasets:
        base = load_care_gnn(args.data_root, ds)
        print(f"\nLoaded {ds}: {base.x.size(0)} nodes, {base.edge_index.size(1)} directed edges, "
              f"{base.x.size(1)} feats")

        todo = [(arm_lbl, lr_ov, w_sc, m, nrm, s)
                for (arm_lbl, lr_ov, w_sc) in settings
                for m in args.models
                for nrm in args.norms
                for s in args.seeds]

        for k, (arm_lbl, lr_ov, w_sc, m, nrm, s) in enumerate(todo, 1):
            hp = dict(HPARAMS[ds][m])
            n_epochs = args.epochs if args.epochs is not None else hp["epochs"]
            lr_val = float(lr_ov if lr_ov is not None else hp["lr"])
            hidden_val = int(round(hp["hidden"] * w_sc))
            concat_hidden = hidden_val * (4 if m == "GAT" else 1)

            f = O / (f"{ds}_{arm_lbl}_lr{lr_tag(lr_val)}_h{concat_hidden}_"
                     f"{m}_{args.init}_{nrm}_seed{s}.json")
            if f.exists():
                print(f"[{k}/{len(todo)}] skip {f.name}")
                continue

            data = stratified_split(base.clone(), seed=s)
            torch.manual_seed(s)
            if device == "cuda":
                torch.cuda.manual_seed_all(s)
            np.random.seed(s)

            res = dict(
                dataset=ds,
                arm=arm_lbl,
                lr=lr_val,
                width_scale=float(w_sc),
                hidden=hidden_val,
                concat_hidden=concat_hidden,
                emb=int(hp["emb"]),
                epochs=int(n_epochs),
                model=m,
                init=args.init,
                norm=nrm,
                seed=s,
                oom=False,
            )

            model = X = EI = Y = trm = vam = tem = logits = emb = prob = None
            try:
                X = data.x.to(device)
                EI = data.edge_index.to(device)
                Y = data.y.clamp(min=0).to(device)
                trm = data.train_mask.to(device)
                vam = data.val_mask.to(device)
                tem = data.test_mask.to(device)

                model = GNN(
                    m, X.size(1), hidden_val, hp["emb"], hp["layers"],
                    hp["dropout"], nrm, init=args.init,
                    aggregator=hp.get("aggr", "mean"),
                ).to(device)

                t0 = time.time()
                _train(model, X, EI, Y, trm | vam, n_epochs, lr_val)
                train_time = time.time() - t0

                model.eval()
                with torch.no_grad():
                    logits, emb = model(X, EI, return_emb=True)
                    prob = F.softmax(logits, dim=1)[:, 1]

                yt = Y[tem].cpu().numpy()
                ys = prob[tem].cpu().numpy()

                res.update(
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

                print(f"[{k}/{len(todo)}] {ds:6s} {arm_lbl:5s} lr={lr_val:.0e} h={concat_hidden:3d} "
                      f"{m:4s} {nrm:5s} s{s}  AUPRC={res['auprc']:.4f} "
                      f"MADrand={res['mad_random']:.4f} ({res['train_time_s']:.0f}s)")
            except torch.cuda.OutOfMemoryError:
                res["oom"] = True
                res.update(auc=float("nan"), auprc=float("nan"),
                           mad=float("nan"), mad_random=float("nan"),
                           train_time_s=float("nan"))
                f.write_text(json.dumps(res, indent=1))
                print(f"[{k}/{len(todo)}] {ds:6s} {arm_lbl:5s} lr={lr_val:.0e} h={concat_hidden:3d} "
                      f"{m:4s} {nrm:5s} s{s}  -> OOM (logged & skipped)")
            finally:
                model = X = EI = Y = trm = vam = tem = logits = emb = prob = None
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()

    rows = [json.loads(p.read_text()) for p in sorted(O.glob("*.json"))]
    df = pd.DataFrame(rows)
    csv_path = O.parent / "hparam_sensitivity.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nMerged {len(df)} runs -> {csv_path}")
    if not len(df):
        return

    # Optional: load baseline rows from main grid CSVs for complete summary readout
    df_all = df.copy()
    if args.grid_dir:
        gdir = Path(args.grid_dir)
        base_frames = []
        for ds in args.datasets:
            gp = gdir / f"{ds}_all.csv"
            if gp.exists():
                g = pd.read_csv(gp)
                g = g[(g["init"] == args.init) & (g["seed"].isin(args.seeds))].copy()
                g["arm"] = "baseline"
                g["lr"] = g["model"].map(lambda mm: HPARAMS[ds][mm]["lr"])
                g["width_scale"] = 1.0
                g["concat_hidden"] = 128
                g["oom"] = False
                base_frames.append(g)
        if base_frames:
            df_all = pd.concat([df_all] + base_frames, ignore_index=True)

    valid = df_all[~df_all["oom"].fillna(False)]
    print("\n=== SUMMARY: Mean AUPRC by (dataset, model, lr, concat_hidden) x norm ===")
    piv = valid.pivot_table(
        index=["dataset", "model", "lr", "concat_hidden"],
        columns="norm", values="auprc",
    )
    order = [c for c in ["none", "batch", "layer", "graph", "pair"] if c in piv.columns]
    piv = piv[order]
    piv["best_norm"] = piv.idxmax(axis=1)
    if {"graph", "batch", "none"} <= set(piv.columns):
        piv["best_across_minus_none"] = piv[["graph", "batch"]].max(axis=1) - piv["none"]
    print(piv.round(4).to_string())

    # Spearman rank correlation of norm ordering against baseline (lr=5e-4, h=128)
    print("\n=== RANK CONSISTENCY vs. BASELINE (lr=5e-4, h=128) ===")
    for (ds, m), g in piv[order].groupby(level=[0, 1]):
        base_key = (ds, m, 5e-4, 128)
        if base_key not in g.index:
            continue
        base_vec = g.loc[base_key].values
        for idx, row in g.iterrows():
            if idx == base_key or np.isnan(row.values).any():
                continue
            rho, pval = stats.spearmanr(base_vec, row.values)
            print(f"  {ds:6s} {m:4s} lr={idx[2]:.0e} h={idx[3]:3d}: "
                  f"Spearman rho={rho:+.3f} (p={pval:.3f})  "
                  f"best={order[int(np.argmax(row.values))]}")


if __name__ == "__main__":
    main()
