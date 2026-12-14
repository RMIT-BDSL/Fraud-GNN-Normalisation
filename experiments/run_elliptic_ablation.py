#!/usr/bin/env python3
"""
Revision Experiment 3 (R1 W3/Sug 4, R2 #3, R3 D4):
Mechanistic Ablation of Elliptic's Preference for LayerNorm.

Across all eight relation graphs of YelpChi and Amazon, across-node per-feature
variance standardisation (GraphNorm / BatchNorm) outperforms LayerNorm. On
Elliptic, however, LayerNorm leads for GCN (0.609 vs. 0.558 GraphNorm / 0.569
BatchNorm) and edges out others for GraphSAGE (0.663 vs. ~0.656).

Reviewers identified three competing, untested hypotheses for Elliptic's unique
behaviour:
  H1 (Pre-aggregated 1-hop features — R1 Sug 4, R2 #3, R3 D4):
      Elliptic's 165 input features consist of 93 local transaction attributes
      (columns 0..92 after excluding time step) plus 72 pre-computed 1-hop
      neighbourhood aggregates (columns 93..164).
      -> Arm `local_only`:   retain only the 93 local transaction features.
      -> Arm `agg_shuffled`: keep all 165 dims, but independently row-permute
                             the 72 aggregated features (destroys signal at
                             fixed input dimension, directly testing R1 Sug 4).
  H2 (Temporal split / covariate shift — R3 D4):
      Elliptic uses strict temporal splits (t=1..29 / 30..39 / 40..49) where
      feature distributions drift over time, whereas YelpChi/Amazon use random
      stratified 60/20/20 splits. Sample-local LayerNorm is invariant to
      inter-timestep covariate shift, whereas BatchNorm running statistics and
      GraphNorm pooled statistics can shift across time.
      -> Arm `stratified`:   full 165 features & full graph, but stratified
                             60/20/20 split over the 46,564 labelled nodes.
  H3 (77% unlabelled nodes diluting across-node statistics — R3 D4):
      Only 22.9% of Elliptic nodes are labelled; BatchNorm/GraphNorm pool across
      all 203,769 nodes (dominated by unlabelled nodes).
      -> Arm `labeled_only`: full 165 features & temporal 29/10/10 split,
                             restricted to the induced subgraph of the 46,564
                             labelled nodes.
  Control (`full_temporal`, optional): unmodified Elliptic (verifies exact
      reproducibility against elliptic_all.csv).

Each arm tests all 5 normalisation operators (none, batch, layer, graph, pair)
across architectures and seeds (default seeds 1, 2, 3 matching the paper's
other secondary sweeps).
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
from torch_geometric.data import Data
from torch_geometric.datasets import EllipticBitcoinDataset
from torch_geometric.utils import subgraph, to_undirected

from run_grid import (GNN, HPARAMS, _train, bootstrap_eval, f1_at_percentiles,
                      mad_metric)

N_LOCAL_FEATS = 93   # cols 2..94 of elliptic_txs_features.csv (excluding txId & time_step)
N_AGG_FEATS = 72     # cols 95..166 of elliptic_txs_features.csv (1-hop neighbourhood aggregates)


def mad_random(emb, sample=20000, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = emb.size(0)
    i = torch.randint(0, n, (sample,), generator=g)
    j = torch.randint(0, n, (sample,), generator=g)
    k = i != j
    a = F.normalize(emb[i[k]], dim=1)
    b = F.normalize(emb[j[k]], dim=1)
    return float((1 - (a * b).sum(1)).mean())


def load_elliptic_with_time(root: str) -> Data:
    """Identical to run_grid.load_elliptic, also attaching `data.tstep` so
    subgraphs preserve the exact temporal split."""
    ds = EllipticBitcoinDataset(root=str(Path(root) / "elliptic"))
    raw = Path(ds.raw_dir)
    feats = pd.read_csv(raw / "elliptic_txs_features.csv", header=None)
    classes = pd.read_csv(raw / "elliptic_txs_classes.csv")
    edges = pd.read_csv(raw / "elliptic_txs_edgelist.csv")

    txid = feats[0].values
    tstep = feats[1].values.astype(int)
    x = torch.tensor(feats.iloc[:, 2:].values, dtype=torch.float)
    assert x.size(1) == N_LOCAL_FEATS + N_AGG_FEATS, (
        f"Expected {N_LOCAL_FEATS + N_AGG_FEATS} Elliptic features, got {x.size(1)}"
    )

    id2idx = {t: i for i, t in enumerate(txid)}
    lbl_map = {"1": 1, "2": 0, "unknown": -1}
    y = torch.full((len(txid),), -1, dtype=torch.long)
    for t_id, c in zip(classes["txId"].values, classes["class"].astype(str).values):
        y[id2idx[t_id]] = lbl_map[c]

    ei = torch.tensor(
        [[id2idx[a] for a in edges["txId1"].values],
         [id2idx[b] for b in edges["txId2"].values]],
        dtype=torch.long,
    )
    ei = to_undirected(ei, num_nodes=len(txid))

    t = torch.tensor(tstep, dtype=torch.long)
    labeled = y >= 0
    data = Data(x=x, edge_index=ei, y=y, tstep=t)
    data.train_mask = labeled & (t <= 29)
    data.val_mask = labeled & (t > 29) & (t <= 39)
    data.test_mask = labeled & (t > 39)
    return data


def stratified_labeled_split(data: Data, seed: int, frac=(0.6, 0.2, 0.2)) -> Data:
    """Stratified 60/20/20 split over LABELLED nodes only (y in {0, 1}).
    Unlabelled nodes (y == -1) stay in the graph for message passing but are
    excluded from all three masks."""
    g = torch.Generator().manual_seed(seed)
    n = data.y.size(0)
    train = torch.zeros(n, dtype=torch.bool)
    val = torch.zeros(n, dtype=torch.bool)
    test = torch.zeros(n, dtype=torch.bool)

    for c in (0, 1):
        idx = torch.nonzero(data.y == c).flatten()
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        n1 = int(frac[0] * idx.numel())
        n2 = int((frac[0] + frac[1]) * idx.numel())
        train[idx[:n1]] = True
        val[idx[n1:n2]] = True
        test[idx[n2:]] = True

    data.train_mask, data.val_mask, data.test_mask = train, val, test
    # Hard safety invariants: never train/evaluate on unlabelled nodes
    assert (data.y[train] >= 0).all() and (data.y[val] >= 0).all() and (data.y[test] >= 0).all()
    assert not (train & val).any() and not (train & test).any() and not (val & test).any()
    assert int((train | val | test).sum()) == int((data.y >= 0).sum())
    return data


def build_arm_data(base: Data, arm: str, seed: int) -> Data:
    """Construct the Elliptic Data object for a given ablation arm."""
    if arm == "full_temporal":
        return base.clone()

    if arm == "local_only":
        d = base.clone()
        d.x = d.x[:, :N_LOCAL_FEATS].clone()
        return d

    if arm == "agg_shuffled":
        d = base.clone()
        g = torch.Generator().manual_seed(1000 + seed)
        perm = torch.randperm(d.x.size(0), generator=g)
        x_new = d.x.clone()
        x_new[:, N_LOCAL_FEATS:] = x_new[perm, N_LOCAL_FEATS:]
        d.x = x_new
        return d

    if arm == "stratified":
        return stratified_labeled_split(base.clone(), seed=seed)

    if arm == "labeled_only":
        labeled = base.y >= 0
        ei_sub, _ = subgraph(labeled, base.edge_index, relabel_nodes=True,
                             num_nodes=base.x.size(0))
        t_sub = base.tstep[labeled]
        y_sub = base.y[labeled]
        d = Data(x=base.x[labeled].clone(), edge_index=ei_sub, y=y_sub.clone(),
                 tstep=t_sub.clone())
        d.train_mask = t_sub <= 29
        d.val_mask = (t_sub > 29) & (t_sub <= 39)
        d.test_mask = t_sub > 39
        assert d.y.min().item() == 0
        assert not (d.train_mask & d.val_mask).any()
        assert not (d.train_mask & d.test_mask).any()
        assert not (d.val_mask & d.test_mask).any()
        return d

    raise ValueError(f"Unknown arm: {arm}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--arms", nargs="+",
                    default=["local_only", "stratified", "labeled_only", "agg_shuffled"],
                    choices=["full_temporal", "local_only", "agg_shuffled",
                             "stratified", "labeled_only"])
    ap.add_argument("--models", nargs="+", default=["GCN", "SAGE", "GAT"])
    ap.add_argument("--norms", nargs="+", default=["none", "batch", "layer", "graph", "pair"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--init", default="default", choices=["default", "xavier", "kaiming"])
    ap.add_argument("--epochs", type=int, default=None,
                    help="Optional epoch override (for fast smoke tests only).")
    ap.add_argument("--skip-gat-on-shuffled", action="store_true", default=True,
                    help="Skip GAT on agg_shuffled to save ~35 min (GAT already prefers "
                         "BatchNorm/GraphNorm on Elliptic). Pass --no-skip-gat-on-shuffled to include.")
    ap.add_argument("--no-skip-gat-on-shuffled", dest="skip_gat_on_shuffled",
                    action="store_false")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    O = Path(args.out)
    O.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    base = load_elliptic_with_time(args.data_root)
    print(f"Elliptic base: {base.x.size(0)} nodes, {base.edge_index.size(1)} directed edges, "
          f"{base.x.size(1)} feats ({N_LOCAL_FEATS} local + {N_AGG_FEATS} agg)")
    print(f"  temporal split labelled counts: train={int(base.train_mask.sum())}, "
          f"val={int(base.val_mask.sum())}, test={int(base.test_mask.sum())}")

    # Log structural summary of each requested arm once
    for arm in args.arms:
        sample_d = build_arm_data(base, arm, seed=args.seeds[0])
        deg = torch.bincount(sample_d.edge_index[0], minlength=sample_d.x.size(0)).float()
        test_pos_rate = float(sample_d.y[sample_d.test_mask].float().mean())
        print(f"  arm={arm:14s}: nodes={sample_d.x.size(0):6d}, edges={sample_d.edge_index.size(1):6d}, "
              f"k={float(deg.mean()):.2f}, iso={float((deg == 0).float().mean()):.3f}, "
              f"feats={sample_d.x.size(1):3d}, test_pos={test_pos_rate:.4f}")

    todo = []
    for arm in args.arms:
        for m in args.models:
            if arm == "agg_shuffled" and m == "GAT" and args.skip_gat_on_shuffled:
                continue
            for nrm in args.norms:
                for s in args.seeds:
                    todo.append((arm, m, nrm, s))

    for k, (arm, m, nrm, s) in enumerate(todo, 1):
        f = O / f"elliptic_{arm}_{m}_{args.init}_{nrm}_seed{s}.json"
        if f.exists():
            print(f"[{k}/{len(todo)}] skip {f.name}")
            continue

        data = build_arm_data(base, arm, seed=s)
        hp = HPARAMS["elliptic"][m]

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
            hp["dropout"], nrm, init=args.init,
            aggregator=hp.get("aggr", "mean"),
        ).to(device)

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
        deg_mean = float(data.edge_index.size(1)) / data.x.size(0)

        res = dict(
            dataset="elliptic",
            arm=arm,
            model=m,
            init=args.init,
            norm=nrm,
            seed=s,
            n_nodes=int(data.x.size(0)),
            n_edges=int(data.edge_index.size(1)),
            n_feats=int(data.x.size(1)),
            mean_degree=round(deg_mean, 3),
            n_train_val=int((data.train_mask | data.val_mask).sum()),
            n_test=int(data.test_mask.sum()),
            test_pos_rate=round(float(yt.mean()), 5),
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
        print(f"[{k}/{len(todo)}] {arm:13s} {m:4s} {nrm:5s} s{s}  "
              f"AUPRC={res['auprc']:.4f} AUC={res['auc']:.4f} "
              f"MADrand={res['mad_random']:.4f} ({res['train_time_s']:.0f}s)")

        del model, X, EI, Y, trm, vam, tem, logits, emb, prob
        if device == "cuda":
            torch.cuda.empty_cache()

    rows = [json.loads(p.read_text()) for p in sorted(O.glob("*.json"))]
    df = pd.DataFrame(rows)
    csv_path = O.parent / "elliptic_ablation.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nMerged {len(df)} runs -> {csv_path}")
    if not len(df):
        return

    print("\n=== SUMMARY: Elliptic Ablation Mean AUPRC (arm x model x norm) ===")
    piv = df.pivot_table(index=["arm", "model"], columns="norm", values="auprc")
    order = [c for c in ["none", "batch", "layer", "graph", "pair"] if c in piv.columns]
    piv = piv[order]
    piv["best_norm"] = piv.idxmax(axis=1)
    if {"layer", "graph"} <= set(piv.columns):
        piv["layer_minus_graph"] = piv["layer"] - piv["graph"]
    if {"layer", "batch"} <= set(piv.columns):
        piv["layer_minus_batch"] = piv["layer"] - piv["batch"]
    print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
